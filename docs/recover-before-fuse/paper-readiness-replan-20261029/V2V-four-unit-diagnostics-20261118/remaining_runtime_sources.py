"""Create and independently reread the actual source packages consumed by the remaining-event workers."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.parse import urlsplit


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(raw):
    return dict(bytes=len(raw),sha256=digest(raw))


def source_packages(work,out):
    from prepare_remaining_slots import CASES,BATCH,read,save,runner,directory
    plan=read(work/'four-unit-diagnostics-20261118/batch-5-23-32-77/plan.json')
    sources={}
    for unit,event in CASES:
        spec=plan['inputs'][str(unit)]
        src,facts=runner(work,spec,unit,event)
        candidate=work/directory(unit,event)
        original=(candidate/'unit77-event287-shared-prefix-inputs.tar.gz' if unit==77 else
                  Path(read(candidate/'worker-package-receipt.json')['path']))
        raw=original.read_bytes()
        assert digest(raw)==spec['sha256']
        files={}
        prefix=f'candidate{unit}/'
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
            for member in archive:
                if member.isdir():continue
                assert member.isfile() and member.name.startswith(prefix)
                name=member.name[len(prefix):]
                assert name not in files and not Path(name).is_absolute() and '..' not in Path(name).parts
                files[name]=archive.extractfile(member).read()
        declared=json.loads(files['runtime-manifest.json'])['sources']
        base={k:pin(files['runtime/'+k]) for k in declared}
        assert len(base)==151 and base==declared
        extras={k:pin(raw) for k,raw in files.items() if k.endswith('.py') and '/' not in k}
        assert {'physical_prefix_accounting_candidate.py','inherited_merge_runtime_candidate.py',
                'indexed_inherited_prefix_namespace.py','run_unit32_event275.py','single_event_common.py'}<=set(extras)
        if unit==77: assert 'shared_retired_prefix_tracker.py' in extras and 'convert_checkpoint_copy.py' in extras
        files['four-slot-remaining.py']=src.encode()
        # All packaged candidate modules are pinned, including helpers reachable only during single-event migration.
        manifest=dict(sources=base,candidate_modules=extras,production_entry=dict(path='four-slot-remaining.py',**pin(src.encode())),
                      candidate_input_sha256=spec['sha256'],diagnostic_batch=BATCH,unit=unit,
                      checkpoint_class=('SharedRetiredPrefixTracker' if unit==77 else 'PhysicalPrefixAccountingTracker'))
        contents=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
        files['runtime-overlay-manifest.json']=contents
        stream=io.BytesIO()
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as output:
            for name,data in sorted(files.items()):
                member=tarfile.TarInfo('candidate/'+name)
                member.size=len(data)
                output.addfile(member,io.BytesIO(data))
        raw=stream.getvalue()
        root=work/f'unit{unit}-four-slot-resume-candidate'
        root.mkdir(exist_ok=True)
        archive_name=f'unit{unit}-resume-inputs.tar.gz'
        save(root/archive_name,raw)
        save(root/'runtime-overlay-manifest.json',contents)
        ref=dict(unit=unit,name=f'unit{unit}-resume-inputs',archive=archive_name,**pin(raw),manifest_sha256=digest(contents),
                 runner_sha256=facts['runner_sha256'],base_sources=len(base),candidate_modules=len(extras))
        save(root/'runtime-source-package-preparation.json',json.dumps(ref,sort_keys=True,indent=2))
        sources[unit]=ref
    return sources


def consume_source(task,slot,unit):
    """Executed inside the remote worker; globals come from the existing pinned worker script."""
    ref=PRODUCTION_SOURCES[unit]
    artifact=task.artifacts[ref['name']]
    assert (artifact.size,artifact.hash)==(ref['bytes'],ref['sha256'])
    assert urlsplit(artifact.url)[:2]==('http','10.100.34.118:8081')
    dst=slot/'registered-production-inputs.tar.gz'
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    with requests.get(artifact.url,headers=headers,stream=True,allow_redirects=False,timeout=(15,120)) as response,dst.open('xb') as f:
        response.raise_for_status()
        for block in response.iter_content(1024**2):
            assert f.tell()+len(block)<=artifact.size
            f.write(block)
    assert dst.stat().st_size==artifact.size and sha(dst)==artifact.hash
    extract(dst,slot/'registered')
    actual=slot/'registered/candidate'
    manifest=actual/'runtime-overlay-manifest.json'
    assert sha(manifest)==ref['manifest_sha256']
    pins=json.loads(manifest.read_bytes())
    for base,pin_map in [(actual/'runtime',pins['sources']),(actual,pins['candidate_modules'])]:
        for name,pin in pin_map.items():
            src=base/name
            assert (src.stat().st_size,sha(src))==(pin['bytes'],pin['sha256'])
    assert sha(actual/'four-slot-remaining.py')==pins['production_entry']['sha256']==ref['runner_sha256']
    return actual


def bind_source_worker(src, sources):
    import inspect
    anchor=src.index('def stage_slot(')
    src=src[:anchor]+'PRODUCTION_SOURCES = '+repr(sources)+'\n\n'+inspect.getsource(consume_source)+'\n\n'+src[anchor:]
    old="""    with run_path.open('x') as output: output.write(source)"""
    assert src.count(old)==1
    src=src.replace(old,"""    candidate=consume_source(task,slot,unit)
    run_path=candidate/'four-slot-remaining.py'
    assert run_path.read_bytes()==source.encode()""")
    old="checkpoint=record['database'],runner_sha256=record['runner_sha256'],"
    assert src.count(old)==1
    src=src.replace(old,old+"\n                             input_package_sha256=PRODUCTION_SOURCES[unit]['sha256'], runtime_overlay_manifest_sha256=PRODUCTION_SOURCES[unit]['manifest_sha256'],")
    compile(src,'registered-four-unit-remaining-worker','exec')
    return src


def register(work, task_id):
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    from prepare_remaining_slots import save
    base=work/'four-unit-diagnostics-20261118/remaining-5-23-32-77'
    data=(base/'worker.py').read_bytes()
    assert b'candidate=consume_source(task,slot,unit)' in data
    task=Task.get_task(task_id=task_id)
    assert task.data.script.diff.encode()==data
    for unit,ref in source_packages(work,base).items():
        root=work/f'unit{unit}-four-slot-resume-candidate'
        raw=(root/ref['archive']).read_bytes()
        assert pin(raw)==dict(bytes=ref['bytes'],sha256=ref['sha256'])
        if ref['name'] not in task.artifacts:
            assert str(task.status)=='created'
            assert task.upload_artifact(ref['name'],root/ref['archive'],wait_on_upload=True)
            task.reload()
        artifact=task.artifacts[ref['name']]
        assert (artifact.hash,artifact.size)==(ref['sha256'],ref['bytes'])
        assert urlsplit(artifact.url)[:2]==('http','10.100.34.118:8081')
        with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          timeout=(15,120),allow_redirects=False,stream=True) as response:
            response.raise_for_status()
            registered=response.raw.read(ref['bytes']+1)
        assert registered==raw
        with tarfile.open(fileobj=io.BytesIO(registered),mode='r:gz') as tar:
            manifest=tar.extractfile('candidate/runtime-overlay-manifest.json').read()
            entry=tar.extractfile('candidate/four-slot-remaining.py').read()
        assert digest(manifest)==ref['manifest_sha256'] and digest(entry)==ref['runner_sha256']
        source=dict(production_task=task.id,input_package_sha256=artifact.hash,
                    members={'candidate/runtime-overlay-manifest.json':digest(manifest),'candidate/four-slot-remaining.py':digest(entry)})
        job=dict(task_id=task.id,queue='GPU4-3090',worker_script_sha256=digest(data),input_sha256=artifact.hash)
        save(root/'resume-registered-runtime-source-readback.json',json.dumps(source,sort_keys=True,indent=2))
        save(root/'clearml-resume-task.json',json.dumps(job,sort_keys=True,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--register-inputs',metavar='EXISTING_PRODUCTION_TASK')
    args=parser.parse_args()
    if args.register_inputs: register(args.work.resolve(),args.register_inputs)
    else: print(json.dumps(source_packages(args.work.resolve(),None),sort_keys=True))
