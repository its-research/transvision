"""Prepare remaining-event runners on 112 using each slot's own accepted checkpoint."""
import argparse
import hashlib
import json
import os
import fcntl
import time
from pathlib import Path
import tarfile
import tempfile
from urllib.parse import urlsplit

from build_four_unit_batch import CASES, FOUR, ONE, directory

BATCH='c3ed61e712364702b951bc3b32203093'
BATCH_SHA='252bb64abe7eacbad23dd5455c263a5aa73dc9167a6111cba24ef195086fd36a'
REFERENCE_SHA='04b7c363d4fc1bb73ba9cfac19dee6317a3f72c9d45051b074c35d3211e59d63'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    """Create an immutable file with fully written contents, including across parallel readers."""
    raw=data.encode() if isinstance(data,str) else data
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(raw)
    name=Path(tmp.name)
    try:
        try: os.link(name,path)
        except FileExistsError: assert path.read_bytes()==raw
    finally:
        name.unlink()


def db_artifact(spec,task):
    artifact=task.artifacts[spec]
    assert urlsplit(artifact.url)[:2]==('http','10.100.34.118:8081')
    return dict(bytes=artifact.size,sha256=artifact.hash)


def runner(work,draft,unit,event):
    src=(work/'unit41-event275-materialized-prefix-candidate/resume_remaining_worker.py').read_text()
    assert sha(src.encode())==REFERENCE_SHA
    where=work/directory(unit,event)
    bundle=(where/'unit77-event287-shared-prefix-inputs.tar.gz' if unit==77 else
            Path(read(where/'worker-package-receipt.json')['path']))
    assert sha(bundle.read_bytes())==draft['sha256']
    with tarfile.open(bundle) as archive:
        binding=json.load(archive.extractfile(f'candidate{unit}/source-binding.json'))
    assert binding['unit_index']==unit and binding['event_ordinal']==event
    data=binding['unit']
    total=data['events']
    start=event+1
    assert start<total and len(data['event_indices'])==total
    if unit==77:
        src=src.replace('from physical_prefix_accounting_candidate import PhysicalPrefixAccountingTracker',
                        'from shared_retired_prefix_tracker import SharedRetiredPrefixTracker as PhysicalPrefixAccountingTracker')
        src=src.replace('tracker._storage_ledger()', 'tracker._prefix_ledger()')
        src=src.replace("ledger['policy']==prep['accounting_policy']",
            """ledger['physical_prefix_records']==audit['total_prefix_nodes']
                assert ledger['logical_prefix_records']==ledger['physical_prefix_records']-ledger['shared_retired_physical_records']+ledger['shared_retired_prefix_references']""")
    left=src.index("    assert proof['task_id']")
    right=src.index("    assert proof['event_id']",left)
    src=src[:left]+f"""    features=read(candidate/'verified-slot-features.json')
    assert proof['task_id']==features['task_id']=={BATCH!r} and proof['diagnostic_readback_passed'] is True
    assert features['unit']=={unit} and features['event_ordinal']=={event} and features['passed'] is True
    assert features['mismatched_features']==[] and features['mismatched_observations']==0
    assert features['atol']==features['rtol']==1e-8 and features['observations']>0
    assert proof['event_id']==features['event_id'] and proof['artifacts']['diagnostic-copy.sqlite']==features['database']
    assert (proof['committed_events'],proof['historical_events_verified'])==({start},{event})
    assert 0<=proof['state_updates']<=proof['max_replay_operations']==65536
"""+src[right:]
    for a,b in ((FOUR,ONE),("==276 and expected",f"=={start} and expected"),("prep['event_ordinal']==275",f"prep['event_ordinal']=={event}"),
                ("['seed']==2027",f"['seed']=={data['seed']}"),("['delay_us']==100000",f"['delay_us']=={data['delay_us']}"),
                ("selected[275]",f"selected[{event}]"),("==310",f"=={total}"),("all_events[:276]",f"all_events[:{start}]"),
                ("tracker.db,276",f"tracker.db,{start}"),("all_events[276:],276",f"all_events[{start}:],{start}"),
                ("events=310,resumed_events=34,original_276_history_sha256=history",f"events={total},resumed_events={total-start},original_{start}_history_sha256=history"),
                ('from run_unit32_event275 import migrate_copy, old_event_digest','from run_unit32_event275 import old_event_digest'),
                ('unit 41 after verified event 275',f'unit {unit} after verified event {event}')):
        assert a in src,a
        src=src.replace(a,b)
    src=src.replace("        limits=tracker.config.state",f"""        limits=tracker.config.state
        assert limits.max_replay_operations==65536
        assert old_event_digest(tracker.db,{event})==prep['original_database_history_sha256']""")
    if 'original_database_history_sha256' not in binding:
        assert unit==23
        src=src.replace("==prep['original_database_history_sha256']",
                        "==read(candidate/'verified-slot-source-history.json')['sha256']")
    src=src.replace("        assert tracker.n==unit['expected_original_factor_rows']",
                    f"        assert tracker.n==unit['expected_original_factor_rows']=={data['expected_original_factor_rows']}")
    compile(src,f'resume_unit{unit}.py','exec')
    return src,dict(unit=unit,event=event,start=start,remaining=total-start,events=total,factor_rows=data['expected_original_factor_rows'],
                    runner_sha256=sha(src.encode()),diagnostic_input_sha256=draft['sha256'],original_history_sha256=binding.get('original_database_history_sha256'))


def ready_slot(work,base,unit,event,spec,draft,task):
    import requests
    from clearml.backend_api.session import Session
    path=work/directory(unit,event)/'four-slot-independent-readback.json'
    features=work/f'unit{unit}-event{event}-four-slot-{BATCH}-independent-feature-probe.json'
    if not path.exists() or not features.exists():
        return None
    proof=read(path)
    numeric=read(features)
    assert task.id==BATCH and sha(task.data.script.diff.encode())==BATCH_SHA
    assert proof['task_id']==numeric['task_id']==BATCH and proof['diagnostic_readback_passed'] is True
    assert numeric['passed'] is True and numeric['mismatched_observations']==0 and numeric['mismatched_features']==[]
    assert numeric['observations']>0 and numeric['atol']==numeric['rtol']==1e-8
    assert (numeric['event_ordinal'],numeric['unit'],numeric['event_id'])==(event,unit,proof['event_id'])
    assert (proof['historical_events_verified'],proof['committed_events'])==(event,spec['start'])
    assert 0<=proof['state_updates']<=proof['max_replay_operations']==65536
    db=db_artifact(f'unit{unit}-diagnostic-copy.sqlite',task)
    assert db==numeric['database']==proof['artifacts']['diagnostic-copy.sqlite']
    key=f'unit{unit}-slot-terminal'
    pin=db_artifact(key,task)
    assert 0<pin['bytes']<1024**2
    with requests.get(task.artifacts[key].url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                      timeout=(15,120),allow_redirects=False,stream=True) as response:
        response.raise_for_status()
        raw=response.raw.read(pin['bytes']+1)
    assert len(raw)==pin['bytes'] and sha(raw)==pin['sha256']
    terminal=json.loads(raw)
    assert terminal['unit']==unit and terminal['exit_code']==0 and terminal['input_sha256']==draft['sha256']
    assert terminal['runner_sha256']==draft['runner_sha256'] and terminal['artifacts']['diagnostic-copy.sqlite']==db
    original_history=spec['original_history_sha256']
    if original_history is None:
        assert unit==23
        a=task.artifacts[f'unit{unit}-source-readback']
        source_pin=db_artifact(f'unit{unit}-source-readback',task)
        assert source_pin==proof['artifacts']['source-readback'] and 0<a.size<1024**2
        with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          timeout=(15,120),allow_redirects=False,stream=True) as response:
            response.raise_for_status()
            source_data=response.raw.read(a.size+1)
        assert len(source_data)==a.size and sha(source_data)==a.hash
        source=json.loads(source_data)
        assert source['source_db_verified'] and source['committed_events']==event
        original_history=source['original_history_sha256']
        assert len(bytes.fromhex(original_history))==32
    record=dict(**spec,source_history=original_history,batch=BATCH,task_worker_sha256=BATCH_SHA,terminal=pin,database=db,readback=proof,features=numeric)
    save(base/f'unit{unit}-eligible.json',json.dumps(record,sort_keys=True,indent=2))
    return record


def compose_worker(src, records, out):
    """Rebind the tested four-card supervisor to four independently qualified checkpoints."""
    assert sha(src.encode())==BATCH_SHA
    case_ids=list(dict(CASES))
    runners={unit:(out/f'resume_unit{unit}.py').read_text() for unit in case_ids}
    if records:
        assert set(records)==set(case_ids)
        assert all(sha(runners[u].encode())==records[u]['runner_sha256'] for u in case_ids)
    data="\nCONTINUATIONS = "+repr(records)+"\nRESUME_RUNNERS = "+repr(runners)+"\n"
    # Reuse source-package pinning, frozen seed verification and serial immutable nominal-asset staging.
    anchor=src.index('def stage_slot(')
    end=src.index('    source_text = runner.read_text()',anchor)
    replaced=src.index('def run_slot(',end)
    staging="""    record=CONTINUATIONS[unit]
    assert record['unit']==unit and record['diagnostic_input_sha256']==spec['sha256']
    db_task=Task.get_task(task_id=record['batch'])
    assert sha_code(db_task.data.script.diff)==record['task_worker_sha256']
    pin=record['database']
    key=f'unit{unit}-diagnostic-copy.sqlite'
    artifact=db_task.artifacts[key]
    assert (artifact.size,artifact.hash)==(pin['bytes'],pin['sha256'])
    assert urlsplit(artifact.url)[:2]==('http','10.100.34.118:8081')
    terminal=db_task.artifacts[f'unit{unit}-slot-terminal']
    assert (terminal.size,terminal.hash)==(record['terminal']['bytes'],record['terminal']['sha256'])
    sqlite=slot/'verified-checkpoint.sqlite'
    with requests.get(artifact.url,headers=headers,stream=True,allow_redirects=False,timeout=(15,240)) as response, sqlite.open('xb') as output:
        response.raise_for_status()
        for block in response.iter_content(1024**2):
            assert output.tell()+len(block)<=artifact.size
            output.write(block)
    assert sqlite.stat().st_size==artifact.size and sha(sqlite)==artifact.hash
    source=RESUME_RUNNERS[unit]
    assert sha_code(source)==record['runner_sha256']
    run_path=candidate/'four-slot-remaining.py'
    with run_path.open('x') as output: output.write(source)
    for name,value in [('verified-slot-readback.json',record['readback']),('verified-slot-features.json',record['features']),
                       ('verified-slot-source-history.json',{'sha256':record['source_history']})]:
        with (candidate/name).open('x') as output: json.dump(value,output)
    return [sys.executable,'-Bu',str(run_path),'--source',str(sqlite),'--seed-inputs',str(root/seed['name']),
            '--output',str(slot/'output'),'--readback',str(candidate/'verified-slot-readback.json'),'--resume-after-verified-event']


"""
    src=src[:anchor]+data+src[anchor:end]+staging+src[replaced:]
    src=src.replace("    commands, assets = {}, {}", """    assert set(specs)==set(CONTINUATIONS)==set(RESUME_RUNNERS)
    required=sum(3*r['database']['bytes'] for r in CONTINUATIONS.values())
    assert shutil.disk_usage(root).free > 454501766510 + required
    commands, assets = {}, {}""",1)
    left=src.index('                names = (')
    right=src.index('            except Exception as error:',left)
    src=src[:left]+"""                expected={'diagnostic-copy.sqlite','resumed-events.jsonl','terminal.json','predictions.jsonl','audit.jsonl'}
                output=slot/'output'
                present={p.name for p in output.iterdir()} if output.is_dir() else set()
                success=code==0 and present==expected
                label='complete-resume' if success else 'resume-partial'
                if present:
                    assert all((output/p).is_file() and not (output/p).is_symlink() for p in present)
                    archive=slot/f'unit{unit}-resume-output.tar.gz'
                    with tarfile.open(archive,'x:gz',compresslevel=2) as tar:
                        tar.add(output,arcname='output')
                    assert task.upload_artifact(f'unit{unit}-{label}',archive,wait_on_upload=True)
                assert success
                record=CONTINUATIONS[unit]
                report=json.loads((output/'terminal.json').read_bytes())
                assert (report['events'], report['resumed_events'],report['factor_rows'],report['state_replay_upper_bound'])==(
                    record['events'],record['remaining'],record['factor_rows'],65536)
                receipt=dict(unit=unit,exit_code=code,gpu_uuid=assignment[unit],input_task=record['batch'],
                             checkpoint=record['database'],runner_sha256=record['runner_sha256'],
                             archive=dict(name=f'unit{unit}-{label}',bytes=archive.stat().st_size,sha256=sha(archive)),
                             independent_numeric_accepted=False)
                proof=slot/'remaining-terminal.json'
                proof.write_text(json.dumps(receipt,sort_keys=True))
                assert task.upload_artifact(f'unit{unit}-remaining-terminal',proof,wait_on_upload=True)
"""+src[right:]
    compile(src,'four-unit-remaining-worker.py','exec')
    from remaining_runtime_sources import bind_source_worker, source_packages
    return bind_source_worker(src,source_packages(out.parents[1],out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--unit',type=int,choices=dict(CASES))
    p.add_argument('--build-worker',action='store_true')
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    work=a.work.resolve()
    bundle=work/'four-unit-diagnostics-20261118'
    diag=bundle/'batch-5-23-32-77'
    assert sha((diag/'worker.py').read_bytes())==BATCH_SHA
    plan=read(diag/'plan.json')
    out=bundle/'remaining-5-23-32-77'
    out.mkdir(exist_ok=True)
    pending={}
    for unit,event in CASES:
        if a.unit and a.unit!=unit: continue
        draft=plan['inputs'][str(unit)]
        runner_src,spec=runner(work,draft,unit,event)
        save(out/f'resume_unit{unit}.py',runner_src)
        pending[unit]=(event,spec,draft)
    if not a.unit:
        compose_worker((diag/'worker.py').read_text(),{},out)
    if a.watch:
        lock=(out/'prepare.lock').open('a')
        try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return
    records={}
    announced=set()
    failed={}
    while pending:
        for unit,(event,spec,draft) in list(pending.items()):
            receipt=work/directory(unit,event)/'four-slot-independent-readback.json'
            features=work/f'unit{unit}-event{event}-four-slot-{BATCH}-independent-feature-probe.json'
            if not receipt.exists() or not features.exists():
                if unit not in announced:
                    print(json.dumps(dict(unit=unit,start=spec['start'],remaining=spec['remaining'],runner_sha256=spec['runner_sha256'],
                                          independent_slot_eligible=False)),flush=True)
                    announced.add(unit)
                continue
            from clearml import Task
            task=Task.get_task(task_id=BATCH)
            if read(features).get('passed') is False:
                failed[unit]='frozen features failed'
                del pending[unit]
                continue
            record=ready_slot(work,out,unit,event,spec,draft,task)
            assert record is not None
            records[unit]=record
            del pending[unit]
            print(json.dumps(dict(unit=unit,start=spec['start'],remaining=spec['remaining'],independent_slot_eligible=True)),flush=True)
        if not a.watch or not pending: break
        time.sleep(30)
    if failed:
        print('Feature mismatches',failed,flush=True)
    if a.build_worker:
        if set(records)!=set(dict(CASES)):
            raise SystemExit('Four passing, independently bound slot receipts are required to assemble this four-GPU worker.')
        source=compose_worker((diag/'worker.py').read_text(),records,out)
        save(out/'worker.py',source)
        print('Prepared four-GPU worker',sha(source.encode()),flush=True)


if __name__=='__main__':
    main()
