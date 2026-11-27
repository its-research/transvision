"""Read the sealed unit 77 join from 216 and add it to the common coverage index."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from collect_revised_unit_receipts import FLAGS
from join_216_collect import RESULTS, publish
from unit77_seal_216 import JOIN, REV, evidence, read, sha, verify
from unit77_stage_216 import CoverageReader, REMOTE, ROOT, SSH, digest, metadata_for, sources
from prepare_control_census import save_once

FOLDER=RESULTS/'unit77'


def make_entry(folder,revision):
    assert revision==REV
    proof=verify(folder)
    assert proof==read(folder/JOIN)
    for kind,flags in FLAGS.items():
        file=folder/'fresh/science/result.json' if kind=='fresh_state' else folder/'inputs'/(kind+'.json')
        report=read(file)
        assert all(report.get('result',report)[k] is True for k in flags)
    return dict(unit=77,mode='ssh216_resumed_six_checks_and_verified_unchanged_ci',host=proof['host'],
                template_task=read(folder/'inputs/stage.json')['template'],database_sha256=proof['database_sha256'],
                events=proof['events'],factor_rows=proof['factor_rows'],proof=str((FOLDER/JOIN).relative_to(ROOT)),
                sha256=sha(folder/JOIN))


def check_sources(folder):
    stage=read(folder/'inputs/stage.json')
    c=CoverageReader()
    template=c.get_task(stage['template'])
    assert digest(template['script']['diff'].encode())==stage['template_sha256']
    for name,data in sources().items():
        assert sha(folder/'inputs'/name)==digest(data)
    for name in ('unit77_control_launch.py','unit77_control_216.py','unit77_join_216.py','unit77_seal_216.py'):
        assert sha(folder/'inputs'/name)==sha(ROOT/name)
    assert sha(folder/'inputs/parallel_fresh_state.py')=='66125a0d2aca959101433349f3059e3b08cbc85b2179283cd7568479d243e17c'
    spec=read(folder/'inputs/unit77.json')
    for ref in [*stage['refs'].values(),stage['archive'],*(r['source_receipt'] for r in spec['intervals'])]:
        task=c.get_task(ref['task'])
        meta=metadata_for(task,ref['key'])
        assert (meta['hash'],meta['content_size'])==(ref['sha256'],ref['bytes'])
        if ref in stage['refs'].values() or ref==stage['archive']:
            assert task['status']=='completed'


def collect():
    remote=REMOTE+'/result/verified-readback'
    packed=subprocess.check_output([*SSH,f'tar -C {remote} -czf - .'])
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        names=set()
        with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz') as ar:
            for item in ar:
                name=Path(item.name)
                assert not name.is_absolute() and '..' not in name.parts
                if item.isdir():continue
                assert item.isfile() and item.size<8*1024**2 and str(name) not in names and len(names)<100
                names.add(str(name))
                p=folder/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(ar.extractfile(item).read())
        assert names=={JOIN,*evidence(folder)}
        entry=make_entry(folder,REV)
        check_sources(folder)
        for name in sorted(names):
            p=FOLDER/name
            p.parent.mkdir(parents=True,exist_ok=True)
            save_once(p,(folder/name).read_bytes())
    assert make_entry(FOLDER,REV)==entry
    publish([entry],REV)
    index=read(ROOT/'revised-coverage-index.json')
    actual,=[r for r in index['joined'] if r['unit']==77]
    assert read(FOLDER/'verified-entry.json')==entry==actual and 77 not in index['pending_ids']
    assert index['confirmed_units']==len(index['joined'])==81-len(index['pending_ids'])
    print('read-back',index['confirmed_units'],'/ 81',entry['sha256'],flush=True)


if __name__=='__main__':
    collect()
