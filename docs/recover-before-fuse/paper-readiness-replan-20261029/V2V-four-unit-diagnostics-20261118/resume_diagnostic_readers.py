"""Build per-slot independent readers without changing any original receipts or monitor."""
import ast
import hashlib

HEADER="""import hashlib,json,sys,time,uuid
from pathlib import Path
from urllib.parse import urlsplit
from clearml import Task
from clearml.backend_api.session import Session
import requests
WORKDIR=Path(__file__).resolve().parent
SLOTS={35,50,59,68}

def registered_json(a):
    assert urlsplit(a.url)[:2]==('http','10.100.34.118:8081') and 0<a.size<1024**2
    with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),allow_redirects=False,stream=True,timeout=(15,120)) as r:
        r.raise_for_status()
        raw=r.raw.read(a.size+1)
    assert (len(raw),hashlib.sha256(raw).hexdigest())==(a.size,a.hash)
    return json.loads(raw)

def slot(unit):
    job=json.loads((WORKDIR/'created-task.json').read_bytes())
    assert job['worker_sha256']==BATCH_SHA
    spec=json.loads((WORKDIR/'dependency-preflight.json').read_bytes())['slots'][str(unit)]
    t=Task.get_task(task_id=job['id'])
    assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==BATCH_SHA
    assert hashlib.sha256(Task.get_task(task_id=spec['draft_id']).data.script.diff.encode()).hexdigest()==spec['draft_sha256']
    key=f'unit{unit}-slot-terminal'
    print(f'Slot {unit} waits for task {t.id}, status {t.status}',flush=True)
    while key not in t.artifacts and str(t.status) in ('created','queued','in_progress'):
        time.sleep(20)
        t.reload()
    receipt=registered_json(t.artifacts[key])
    devices=registered_json(t.artifacts['four-card-slot-admission'])
    assert set(map(int,devices))==SLOTS and len({uuid.UUID(x) for x in devices.values()})==4
    assert receipt['unit']==unit and receipt['gpu_uuid']==devices[str(unit)]
    assert receipt['source_task']==spec['draft_id'] and receipt['source_worker_sha256']==spec['draft_sha256']
    assert receipt['slot_worker_sha256']==spec['slot_worker_sha256'] and receipt['runner_sha256']==spec['runner_sha256']
    assert receipt['slot_passed'] and receipt['exit_code']==0 and set(receipt['artifacts'])==set(spec['outputs'])
    for name,pin in receipt['artifacts'].items():
        a=t.artifacts[name]
        assert (a.hash,a.size)==(pin['sha256'],pin['bytes']) and urlsplit(a.url)[:2]==('http','10.100.34.118:8081')
    return t,spec,receipt
"""

def generate(work,out,sha,specs):
    prefix='BATCH_SHA='+repr(sha)+'\n'+HEADER+'\n'
    common=work/'watch_shared_prefix_diagnostics.py'
    src=common.read_text()
    begin=src.index("    task=Task.get_task(task_id=job['task_id'])")
    end=src.index("    headers=Session()",begin)
    shared=src[:begin]+"""    task,spec,slot_proof=slot(unit)
    assert spec['draft_id']==job['task_id'] and spec['history_sha256']==source['history_sha256']
    status='slot_completed'
    success=True
"""+src[end:]
    shared=shared.replace("log=WORK/f'{stem}-diagnostic-log-readback.txt'","log=WORKDIR/f'{stem}-diagnostic-log-readback.txt'")
    shared=shared.replace("out=WORK/f'{stem}-terminal-readback.json'","out=WORKDIR/f'{stem}-terminal-readback.json'")
    shared=shared.replace("proof=dict(unit_index=unit,", "proof=dict(slot_terminal=slot_proof,unit_index=unit,")
    first=ast.parse((work/'verify-units5-23-32-original-features.py').read_text())
    probe=next(ast.literal_eval(n.value) for n in first.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='probe' for t in n.targets))
    assert 'np.isclose(v,z,atol=oracle.ATOL,rtol=oracle.RTOL)' in probe
    shared=shared.replace('            checks=check_result(unit,db_path,prepared,docs)', '''            checks=check_result(unit,db_path,prepared,docs)
            import os,subprocess
            stage=db_path.parent
            os.link(db_path,stage/'diagnostic-copy.sqlite')
            (stage/'probe.py').write_text(FROZEN_PROBE)
            namespace=WORK.parent/'rbf-approved-V2V-unit6-control-preparation-20261101/namespace'
            command=['docker','run','--rm','--pull','never','--network','none','--read-only','--tmpfs','/tmp',
                     '--user',f'{os.getuid()}:{os.getgid()}','-v',f'{namespace}:/Volumes/Data/test/recover-before-fuse:ro',
                     '-v',f'{WORK}/pinned-original-paths/docs:/Users/lbin/transvision/docs:ro','-v',f'{stage}:/data:ro',
                     '--entrypoint','python3','e5b249d993f9','-Bu','/data/probe.py',str(unit),str(ordinal),pins['diagnostic-copy.sqlite']['sha256']]
            numerical=json.loads(subprocess.check_output(command,text=True).splitlines()[-1])
            assert numerical['event_id']==prepared['event_id'] and numerical['unit']==unit and numerical['event_ordinal']==ordinal
            assert numerical['atol']==numerical['rtol']==1e-8
            prefix=read(WORK/f'unit{unit}-original-prefix-frozen-raw-readback.json')
            assert prefix['source_task']==job['failed_producer'] and prefix['database']==source['source_db']
            assert prefix['events']==ordinal and prefix['features']==203 and prefix['raw_features_passed']
            checks.update(original_203_feature_probe=numerical,independent_numeric_passed=numerical['passed'],
                          prior_frozen_observations=prefix['observations'],whole_unit_accepted=False)''')
    shared='FROZEN_PROBE='+repr(probe)+'\n'+shared
    result={}
    for u in (50,59,68):
        result[f'readback_{u}.py']=prefix+'sys.path.insert(0,'+repr(str(work))+')\n'+shared+f'\nif __name__=="__main__": run({u})\n'
    c=work/'unit35-event68-state-replay-candidate'
    src=(c/'readback_pinned_3090_resume.py').read_text()
    begin=src.index('here=Path(')
    end=src.index("artifact=task.artifacts['unit35-complete-resume']")
    new=f"""here=Path({str(c)!r})
prep=json.loads((here/'preparation-receipt.json').read_bytes())
handoff=json.loads((here/'pinned-3090-handoff-preflight.json').read_bytes())
task,spec,slot_proof=slot(35)
assert handoff['production_task']==spec['draft_id'] and handoff['expected_prefix_sha256']==spec['history_sha256']
"""
    src=src[:begin]+new+src[end:]
    src=src.replace("f'v2v-unit35-pinned-3090-complete-resume-{os.getuid()}'","f'v2v-unit35-four-slot-{task.id}-{os.getuid()}'")
    src=src.replace("receipt=here/'clearml-pinned-3090-resume-readback.json'","receipt=WORKDIR/'unit35-complete-readback.json'")
    src=src.replace("proof=dict(task=", "proof=dict(slot_terminal=slot_proof,task=")
    result['readback_35.py']=prefix+src
    src=(work/'accept-unit35-pinned-3090-resume.py').read_text()
    src=src.replace("job=read(previous/'clearml-pinned-3090-resume-task.json')",
        """old=read(previous/'clearml-pinned-3090-resume-task.json')
task,spec,slot_proof=slot(35)
assert spec['draft_id']==old['task_id'] and spec['draft_sha256']==old['worker_sha256']
job=dict(old,task_id=task.id,worker_sha256=BATCH_SHA)""")
    src=src.replace("proof_path=previous/'clearml-pinned-3090-resume-readback.json'","proof_path=WORKDIR/'unit35-complete-readback.json'")
    src=src.replace("assert str(t.status)=='completed' and proof['task']==t.id","assert proof['slot_terminal']==slot_proof and proof['task']==t.id")
    src=src.replace("assert handoff['production_task']==job['task_id'] and handoff['worker_script_sha256']==job['worker_sha256']",
                    """assert handoff['production_task']==spec['draft_id'] and handoff['worker_script_sha256']==spec['draft_sha256']
assert handoff['worker_embedded_runner_sha256']==spec['original_runner_sha256']
handoff=dict(handoff,production_task=t.id,worker_script_sha256=BATCH_SHA,worker_embedded_runner_sha256=spec['runner_sha256'])""")
    src=src.replace("candidate=w/'unit35-pinned-3090-resume-candidate'","candidate=WORKDIR/'unit35-four-slot-acceptance'")
    result['accept_35.py']=prefix+src
    result['follow_35.py']="""import json,subprocess,sys
from pathlib import Path
out=Path(__file__).resolve().parent
work=out.parent
if not (out/'unit35-complete-readback.json').exists():
    subprocess.run([sys.executable,'-Bu',str(out/'readback_35.py')],cwd=work,check=True)
subprocess.run([sys.executable,'-Bu',str(out/'accept_35.py')],cwd=work,check=True)
"""
    result['follow_35.py'] += """
import hashlib,os,time
sys.path.insert(0,str(work))
from resumed_coverage_row import CANDIDATES,resumed_row
from clearml import Task
candidate=out/'unit35-four-slot-acceptance'
registered=json.loads((out/'created-task.json').read_bytes())['id']
assert json.loads((candidate/'clearml-resume-task.json').read_bytes())['task_id']==registered
root=candidate/'resumed-independent-readback'
pid=int((candidate/'supervisor.pid').read_text())
while not (root/'independent-observed-exit.json').exists():
    if not Path(f'/proc/{pid}').exists():
        raise RuntimeError('Unit 35 independent supervisor exited without verified receipt')
    time.sleep(20)
inventory=work.parent/'rbf-approved-V2V-unit6-control-preparation-20261101/namespace/V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json'
coverage=json.loads((work/'current-source-aware-coverage.json').read_bytes())
assert hashlib.sha256(inventory.read_bytes()).hexdigest()==coverage['original_units_SHA256']
original=json.loads(inventory.read_bytes())['units'][35]
canonical=work/CANDIDATES[35]
CANDIDATES[35]=str(candidate.relative_to(work))
row=resumed_row(work,35,original)
assert row['resume_producer_task']==registered and row['events']==375 and row['factor_rows']==48000
with (out/'unit35-verified-source-join-row.json').open('x') as file: json.dump(row,file,indent=2)
if not canonical.exists():
    spec=json.loads((out/'dependency-preflight.json').read_bytes())['slots']['35']
    assert str(Task.get_task(task_id=spec['draft_id']).status)=='created'
    canonical.symlink_to(candidate,target_is_directory=True)
assert canonical.resolve()==candidate, 'source join row is saved; another producer owns the canonical directory'
print('Unit 35 batch source join available to existing coverage merger',registered,flush=True)
"""
    return result
