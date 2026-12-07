"""Seal official Linux wheel bytes and dependency closure, without installation."""
import datetime
import email.parser
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile
import sys

try:
    import packaging
except ModuleNotFoundError:
    # Existing pip-vendored pure-Python metadata parser; no package installation.
    vendor=Path('/opt/homebrew/lib/python3.14/site-packages/pip/_vendor')
    assert (vendor/'packaging').is_dir()
    sys.path.append(str(vendor))

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
import requests

HERE=Path(__file__).resolve().parent
ROOT=Path('/Volumes/Data/test/recover-before-fuse/V2V-A100-scorer-runtime-wheels-20261021')
PINS={'numpy':'1.26.4','scipy':'1.14.1','cryptography':'46.0.3','cffi':'2.1.1','pycparser':'3.0'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    assert not (ROOT/'runtime-dependencies.tar.gz').exists()
    rows={};distributions={};closure=[];import_pins={}
    environment=default_environment()
    environment.update(python_version='3.12',python_full_version='3.12.3',
                       implementation_version='3.12.3',sys_platform='linux',os_name='posix',
                       platform_system='Linux',platform_machine='x86_64',
                       platform_python_implementation='CPython',implementation_name='cpython',extra='')
    with requests.Session() as http:
        for path in sorted(ROOT.glob('*.whl')):
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None
                names=[n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
                assert len(names)==1
                metadata=email.parser.BytesParser().parsebytes(archive.read(names[0]))
                distribution=canonicalize_name(metadata['Name']);version=metadata['Version']
                assert distribution in PINS and PINS[distribution]==version and distribution not in distributions
                import_pins[distribution]=hashlib.sha256(archive.read(distribution+'/__init__.py')).hexdigest()
                assert '3.12.3' in SpecifierSet(metadata['Requires-Python'])
                for raw in metadata.get_all('Requires-Dist',[]):
                    requirement=Requirement(raw)
                    if requirement.marker is not None and not requirement.marker.evaluate(environment):continue
                    dependency=canonicalize_name(requirement.name)
                    assert dependency in PINS and PINS[dependency] in requirement.specifier
                    closure.append(dict(distribution=distribution,required=dependency,version=PINS[dependency]))
            url='https://pypi.org/pypi/'+distribution+'/'+version+'/json'
            response=http.get(url,timeout=(10,30));response.raise_for_status()
            (ROOT/(distribution+'-official-release.json')).write_bytes(response.content)
            published=next(r for r in response.json()['urls'] if r['filename']==path.name)
            digest=sha(path);assert digest==published['digests']['sha256'] and path.stat().st_size==published['size']
            member='runtime-wheels/'+path.name
            rows[member]=dict(bytes=path.stat().st_size,sha256=digest,distribution=distribution,version=version)
            distributions[distribution]=dict(filename=path.name,sha256=digest,official_release=url,
                                             published_download=published['url'],metadata_dependency_closure_checked=True)
    assert set(distributions)==set(PINS) and len(rows)==5
    output=ROOT/'runtime-dependencies.tar.gz'
    with tarfile.open(output,'x:gz',compresslevel=1) as target:
        for name,row in rows.items():
            path=ROOT/Path(name).name
            info=tarfile.TarInfo(name);info.size=row['bytes'];info.mode=0o644;info.mtime=0
            with path.open('rb') as stream:target.addfile(info,stream)
    observed=set()
    with tarfile.open(output,'r|gz') as source:
        for member in source:
            assert member.isfile() and member.name in rows and member.name not in observed
            h=hashlib.sha256();size=0
            with source.extractfile(member) as stream:
                for block in iter(lambda:stream.read(1024**2),b''):h.update(block);size+=len(block)
            assert size==rows[member.name]['bytes'] and h.hexdigest()==rows[member.name]['sha256']
            observed.add(member.name)
    assert observed==set(rows)
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),dependency_pins=PINS,
                dependency_import_sha256=import_pins,
                archive=dict(path=str(output),bytes=output.stat().st_size,sha256=sha(output)),
                members=rows,official_distribution_sources=distributions,active_dependency_edges=closure,
                target_python='3.12',target_system='Linux x86_64',all_wheel_bytes_verified_against_official_PyPI=True,
                all_archive_members_read_back=True,actual_Linux_installation_or_import_tested=False,
                actual_model_execution=False,retry_submitted=False,scientific_acceptance=False)
    path=HERE/'A100-scorer-runtime-wheel-package-20261021.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('members','official_distribution_sources')}))


if __name__=='__main__':main()
