"""Unpublished four-card ClearML software-runtime candidate; no model execution.

Specific publication/execution approval and a fresh non-overlap dispatcher are
required. Never enqueue this file directly from a historical resource snapshot.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import subprocess
import tarfile
import time
import traceback

FILES = 'http://10.100.34.118:8081'
BASE = FILES+'/Thesis/Recover-Before-Fuse/Diagnostics/SparseCoop%20ubuntu26-2%20six%20frozen%20files%20authorized%20publication%2020261024.a653a05bf5904d9285e7b8dc7fb48cb0/artifacts/'
ASSETS = [
    ('frozen-runtime.tar.gz', 2392552132, 'e27c561ee6ff083a6834ee8ded2632f74cbf7bb12ed92040adac35fddf22b2a7', BASE+'frozen-runtime.tar.gz/frozen-runtime.tar.gz'),
    ('python-base-libraries.tar.gz', 53072125, '0b55237da5fb0a30ea987717c82fc81f85df223a80bd2380de0e46613b73654b', BASE+'python-base-libraries.tar.gz/python-base-libraries.tar.gz'),
    ('public-native-build-prerequisites.tar.gz', 1357245, 'f575ef3795b06cc670009879348a3563ee8bdc789e97ae12ffdb8d7c6d5ea727',
     FILES+'/Thesis/Recover-Before-Fuse/Diagnostics/SparseCoop%20original%20public%20software%20prerequisite%20mirror%2020261024.535500e0eece4125919040355b3ebd43/artifacts/public-native-build-prerequisites.tar.gz/public-native-build-prerequisites.tar.gz'),
]
COMPONENT_BYTES = 10795
COMPONENT_SHA = '862f14c5dcb8e40de0bb63030c0d5e9dbb78e5bf3fdb798e976a2045f6a40c94'
WORKERS = {'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
RESERVE = 8*1024**3


def need(ok, message):
    if not ok:
        raise ValueError(message)


def select_worker_binding(worker, serialized):
    need(worker in WORKERS, 'actual worker is one original four-card group')
    bindings = json.loads(serialized)
    need(type(bindings) is dict and set(bindings) == WORKERS,
         'both shared-queue consumers have explicit frozen bindings')
    all_uuids = set()
    for name, binding in bindings.items():
        need(type(binding) is dict and set(binding) == {'GPU_UUIDs', 'cache_parent'},
             'only original UUID and storage bindings')
        uuids = binding['GPU_UUIDs']
        need(type(uuids) is list and len(uuids) == 4 and
             all(type(value) is str and value.startswith('GPU-') for value in uuids),
             'four explicit GPU UUID strings')
        need(len(set(uuids)) == 4 and not all_uuids.intersection(uuids),
             'shared-queue groups are physically disjoint')
        need(type(binding['cache_parent']) is str and Path(binding['cache_parent']).is_absolute(),
             'explicit absolute cache parent for each group')
        all_uuids.update(uuids)
    return bindings[worker]


def fingerprint(path):
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            digest.update(block)
            count += len(block)
    return dict(bytes=count, sha256=digest.hexdigest())


def download(url, path, size, expected):
    import requests
    from clearml.backend_api.session import Session
    need(url.startswith(FILES+'/'), 'original file-server destination only')
    with requests.get(url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                      stream=True, allow_redirects=False, timeout=(15, 120)) as response:
        response.raise_for_status()
        need(response.status_code == 200, 'exact download status')
        response.raw.decode_content = False
        count = 0
        with path.open('xb') as target:
            for block in iter(lambda: response.raw.read(4*1024**2), b''):
                count += len(block)
                need(count <= size, 'download size exceeds registered source')
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
    need(fingerprint(path) == dict(bytes=size, sha256=expected), 'full saved download identity')


def runtime_members(path, all_file_destinations=None):
    seen = set()
    if all_file_destinations is None:
        all_file_destinations = set()
    payload = 0
    prefixes = ('opt/cooptrack/', 'work/')
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name.rstrip('/')
            parts = PurePosixPath(name)
            need(not parts.is_absolute() and '..' not in parts.parts and name not in seen,
                 'safe unique runtime member')
            need(name in ('opt/cooptrack', 'work') or name.startswith(prefixes), 'original runtime prefixes')
            need(member.isfile() or member.isdir() or member.issym() or member.islnk(), 'runtime member type')
            destination = Path('/')/name
            if member.isdir():
                need(not destination.is_symlink() and
                     (not destination.exists() or destination.is_dir()), 'ordinary runtime directory')
            else:
                need(name not in all_file_destinations and not destination.exists() and
                     not destination.is_symlink(), 'do not overwrite existing or cross-archive files')
                all_file_destinations.add(name)
            need(not any(parent.is_symlink() for parent in destination.parents),
                 'no existing symlink parent during restoration')
            if member.issym() or member.islnk():
                target = member.linkname
                if not target.startswith('/'):
                    target = posixpath.join(posixpath.dirname(name), target) if member.issym() else target
                target = posixpath.normpath('/'+target.lstrip('/'))
                need(target in ('/opt/cooptrack', '/work') or
                     target.startswith(('/opt/cooptrack/', '/work/')), 'runtime link stays in owned prefixes')
            if member.isfile():
                payload += member.size
            seen.add(name)
    return dict(member_count=len(seen), regular_payload_bytes=payload)


def unpack_components(path, destination):
    destination.mkdir()
    saved = {}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            need(member.isfile() and '/' not in member.name and '\\' not in member.name and
                 member.name not in ('', '.', '..') and member.name not in saved,
                 'unique flat regular component member')
            need(member.size <= 1024**2, 'bounded component source')
            data = archive.extractfile(member).read()
            need(len(data) == member.size, 'complete component member')
            with (destination/member.name).open('xb') as target:
                target.write(data)
            saved[member.name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    need(len(saved) == 9 and 'component-manifest.json' in saved, 'exact component package members')
    manifest = json.loads((destination/'component-manifest.json').read_bytes())
    need(set(manifest['members']) == set(saved)-{'component-manifest.json'}, 'exact component manifest')
    for name, spec in manifest['members'].items():
        need(saved[name] == spec, 'full component member identity')
    return saved


def main():
    from clearml import Task
    task = Task.init()
    params = task.get_parameters()
    # Initial errors stay in ClearML console; no workload begins before these.
    need(params.get('General/four_card_component_once_authorized') == 'yes', 'specific once authorization')
    worker = os.environ.get('CLEARML_WORKER_ID')
    selected = select_worker_binding(worker, params['General/candidate_bindings_json'])
    parent = Path(selected['cache_parent'])
    need(parent.is_absolute() and parent.is_dir() and not parent.is_symlink(), 'admitted existing cache parent')
    mount = json.loads(subprocess.check_output(['findmnt', '-J', '-T', str(parent), '-o', 'TARGET,SOURCE,FSTYPE'], text=True))
    rows = mount['filesystems']
    need(len(rows) == 1 and rows[0]['fstype'] in ('ext4', 'xfs'), 'native cache filesystem')
    out = parent/('rbf-fourcard-components-'+task.id)
    out.mkdir()  # Exclude resumed or reused attempts.
    started = time.monotonic()
    report = dict(task_id=task.id, worker=worker, started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  passed=False, model_executed=False, dataset_executed=False,
                  actual_four_GPU_model_qualified=False, full_training_admitted=False,
                  teacher_modified=False, automatic_retry=False, stages=[])
    try:
        expected_uuids = selected['GPU_UUIDs']
        need(type(expected_uuids) is list and len(expected_uuids) == len(set(expected_uuids)) == 4,
             'four independently admitted UUIDs')
        gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
        need(set(row.strip() for row in gpu_rows) == set(expected_uuids), 'visible physical four UUID binding')
        busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).splitlines()
        need(not set(row.strip() for row in busy).intersection(expected_uuids), 'target GPUs not occupied')
        need(not Path('/opt/cooptrack').exists() and not Path('/work/native-py38-venv').exists(),
             'do not overwrite original environment')
        need(shutil.disk_usage(out).free >= sum(row[1] for row in ASSETS)+COMPONENT_BYTES+RESERVE,
             'compressed inputs plus retained output reserve')
        report['resources'] = dict(mount=rows[0], GPU_UUIDs=expected_uuids,
                                   initial_cache_free=shutil.disk_usage(out).free,
                                   initial_system_free=shutil.disk_usage('/').free)
        publisher = Task.get_task(task_id=params['General/components_publication_task'])
        asset = publisher.artifacts['four-card-runtime-components.tar.gz']
        need(asset.size == COMPONENT_BYTES and asset.hash == COMPONENT_SHA, 'registered frozen component package')
        package = out/'four-card-runtime-components.tar.gz'
        download(asset.url, package, COMPONENT_BYTES, COMPONENT_SHA)
        sources = out/'components'
        report['component_sources'] = unpack_components(package, sources)
        report['assets'] = []
        all_file_destinations = set()
        for name, size, sha, url in ASSETS:
            path = out/name
            download(url, path, size, sha)
            scan = runtime_members(path, all_file_destinations)
            report['assets'].append(dict(name=name, bytes=size, sha256=sha, **scan))
            report['stages'].append('saved_SHA_and_members:'+name)
        payload = sum(row['regular_payload_bytes'] for row in report['assets'])
        need(shutil.disk_usage('/').free >= payload+RESERVE, 'system extraction payload plus retained reserve')
        # Exact pinned original archives only, after full SHA and path checks.
        for name, _, _, _ in ASSETS:
            subprocess.run(['tar', '-xzf', str(out/name), '-C', '/'], check=True)
        python_link = Path('/opt/cooptrack/bin/python')
        need(not python_link.exists(), 'original python alias absent')
        python_link.symlink_to('python3.8')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(sources),
                   LD_LIBRARY_PATH='/opt/cooptrack/lib:/opt/cooptrack/lib/public-system:/work/toolkit/usr/local/cuda-11.6/lib64:'+
                   os.environ.get('LD_LIBRARY_PATH', ''))
        with (out/'components.stdout').open('xb') as stdout, (out/'components.stderr').open('xb') as stderr:
            child = subprocess.run(['/work/native-py38-venv/bin/python', '-B',
                                    str(sources/'run_original_runtime_components.py'),
                                    '--sources', str(sources), '--output', str(out/'component-results')],
                                   env=env, stdout=stdout, stderr=stderr, check=False)
        report['component_exit_code'] = child.returncode
        need(child.returncode == 0, 'original-runtime components failed; no retry')
        result = json.loads((out/'component-results/runtime-components-result.json').read_bytes())
        need(result['passed'] is True and result['actual_SparseCoop_model_step_qualified'] is False,
             'software-only completion and claim boundary')
        report['passed'] = True
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        report.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      wall_seconds=time.monotonic()-started, owned_directory_retained=str(out))
        small = [path for path in out.rglob('*') if path.is_file() and not path.is_symlink()
                 and path.suffix in ('.json', '.stdout', '.stderr') and 'components' not in path.relative_to(out).parts]
        report['registered_small_files'] = {str(path.relative_to(out)): fingerprint(path) for path in small}
        result_path = out/'software-runtime-result.json'
        with result_path.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        for path in small+[result_path]:
            task.upload_artifact('runtime/'+str(path.relative_to(out)), artifact_object=str(path),
                                 wait_on_upload=True, auto_delete_file=False)
        print(json.dumps(report), flush=True)
    need(report['passed'], 'runtime candidate failed; preserve same attempt')


if __name__ == '__main__':
    main()
