"""Build a four-unit RTX 3090 diagnostic and its independent readers on host 112."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tarfile

CASES = ((5, 272), (23, 273), (32, 275), (77, 287))
BASE_SHA = '19d2d7002922f17a52a2f4e8ee8acd13ec577467f760e0b22c3c715e67ac8cb2'
FOUR = '    assert torch.cuda.is_available() and torch.cuda.device_count()==4'
ONE = """    import os
    import uuid
    import numpy
    import scipy
    assert (numpy.__version__, scipy.__version__) == ('1.26.4', '1.14.1')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    value = torch.cuda.get_device_properties(0).uuid
    actual_uuid = uuid.UUID(bytes=bytes(value)) if isinstance(value,(bytes,bytearray)) else uuid.UUID(str(value).removeprefix('GPU-'))
    assert str(actual_uuid) == os.environ['V2V_SLOT_UUID']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-' + str(actual_uuid)
    assert (torch.tensor([2., 3.], device='cuda:0')**2).sum().item() == 13
    print('Verified slot GPU ' + str(actual_uuid), flush=True)"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def directory(unit, event):
    return (f'unit{unit}-event{event}-materialized-prefix-candidate' if unit != 77
            else 'unit77-event287-shared-retired-prefix-candidate')


def load(path):
    return json.loads(path.read_bytes())


def unit_inputs(work, unit, event, assets, gate_items):
    path = work / directory(unit, event)
    draft = load(path/('clearml-task.json' if unit == 77 else 'clearml-pinned-3090-task.json'))
    assert digest((path/'clearml_worker_pinned_3090.py').read_bytes()) == draft['worker_script_sha256']
    bundle = (path/'unit77-event287-shared-prefix-inputs.tar.gz' if unit == 77
              else Path(load(path/'worker-package-receipt.json')['path']))
    assert digest(bundle.read_bytes()) == draft['input_sha256']
    with tarfile.open(bundle, 'r:gz') as tar:
        prefix = f'candidate{unit}/'
        runner = tar.extractfile(prefix + f'run_event{event}_worker.py').read().decode()
        binding = json.load(tar.extractfile(prefix + 'source-binding.json'))
        assert binding['unit_index'] == unit and binding['event_ordinal'] == event
        for item in json.load(tar.extractfile(prefix + 'nominal-assets.json')):
            previous = assets.setdefault(item['path'], item['sha256'])
            assert previous == item['sha256']
    assert runner.count(FOUR) == 1 and runner.count("device='cuda:0'") == 1
    adapted = runner.replace(FOUR, ONE)
    compile(adapted, f'unit{unit}-slot.py', 'exec')
    seed = binding['original_inputs']
    assert seed['sha256'] == gate_items[seed['name']]['sha256']
    return dict(event=event, draft_id=draft['task_id'], draft_sha256=draft['worker_script_sha256'],
                source_task=draft.get('prior_task', draft['task_id']), bytes=bundle.stat().st_size,
                sha256=draft['input_sha256'], seed=seed['name'], seed_sha256=seed['sha256'],
                original_runner_sha256=digest(runner.encode()), runner_sha256=digest(adapted.encode()),
                copy_and_source_bytes=sum(v['bytes'] for v in binding['failed_members'].values())
                    + 2*binding['failed_members']['sequence-0.sqlite']['bytes'])


def worker(work, slot_runtime):
    base = (work/'units25-28-3090-four-card-production.py').read_text()
    assert digest(base.encode()) == BASE_SHA
    nodes = ast.parse(base).body
    funcs = {node.name: ast.get_source_segment(base, node) for node in nodes if isinstance(node, ast.FunctionDef)}
    plan = next(ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign) and
                isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'PLAN')
    plan = {k:plan[k] for k in ('items','runtime_manifest','gate_manifest','dependency_members','dependency_pins')}
    for item in plan['items']:
        from urllib.parse import urlsplit
        assert urlsplit(item['url'])[:2] == ('http','10.100.34.118:8081')
    assets = {}
    items = {item['name']:item for item in plan['items']}
    specs = {u:unit_inputs(work,u,e,assets,items) for u,e in CASES}
    body = funcs['main']
    gate = body[body.index('        gpu = subprocess.check_output'):body.index('        import time, threading')]
    # This historical file stored its lists of admitted UUIDs as lists. Compare like sets.
    gate = gate.replace('physical == worker_sets[worker]', 'physical == set(worker_sets[worker])')
    assert 'physical == set(worker_sets[worker])' in gate
    gate = gate.replace('454501766510 + 2 * 1024 ** 3',
                        "454501766510 + sum(s['copy_and_source_bytes'] for s in SLOTS.values())")
    head = """from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile, uuid
import requests
from clearml import Task
from clearml.backend_api.session import Session
"""
    prepare = """def main():
    assert not sys.flags.optimize
    task = Task.init()
    for spec in SLOTS.values():
        draft = Task.get_task(task_id=spec['draft_id'])
        assert str(draft.status)=='created' and sha_code(draft.data.script.diff)==spec['draft_sha256']
    native_base=Path('/clearml_agent_cache')
    assert native_base.is_dir() and not any(p.is_symlink() for p in (native_base,*native_base.parents))
    require_native_production_mount(native_base,Path('/proc/self/mountinfo').read_text())
    with tempfile.TemporaryDirectory(prefix='v2v-four-diagnostics-',dir=native_base) as temp:
        root=Path(temp)
"""
    end = """
        devices=[canonical_uuid(torch.cuda.get_device_properties(i).uuid) for i in range(4)]
        finish_four(task, root, devices, env)

if __name__=='__main__':
    main()
"""
    pieces = [head, "PLAN = "+repr(plan), "SLOTS = "+repr(specs), "FOUR_CARD_ASSERTION = "+repr(FOUR),
              "SLOT_ASSERTION = "+repr(ONE), funcs['sha'], funcs['extract'], funcs['require_native_production_mount'],
              "def sha_code(text):\n    return hashlib.sha256(text.encode()).hexdigest()", slot_runtime,
              prepare + gate + end]
    payload = '\n\n'.join(pieces)
    compile(payload, 'four-diagnostic-worker.py', 'exec')
    return payload,specs,len(assets)


def reader(work, unit, spec, batch_sha):
    event=spec['event']
    path=work/directory(unit,event)
    name='readback_clearml.py' if unit==77 else 'readback_clearml_pinned_3090.py'
    src=(path/name).read_text()
    begin=src.index('here=Path(')
    end=src.index('names=(',begin)
    original_out=src[src.index("with (here/"):].split(".open('x')",1)[0]
    expected_output=("with (here/'clearml-independent-readback.json')" if unit==77
                     else "with (here/'clearml-pinned-3090-independent-readback.json')")
    assert original_out==expected_output
    binding_name='candidate77/source-binding.json' if unit==77 else 'source-binding.json'
    head=f"""import sys
here=Path(sys.argv[1]).resolve()/{path.name!r}
def read(p): return json.loads(p.read_bytes())
binding=read(here/{binding_name!r})
original=read(here.parent/'unit{unit}-failed-partial-stream-readback.json')
task=Task.get_task(task_id=sys.argv[2])
assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()=={batch_sha!r}
key='unit{unit}-slot-terminal'
while key not in task.artifacts and str(task.status) in ('created','queued','in_progress'):
    time.sleep(15)
    task.reload()
def verified_json(a):
    assert urlsplit(a.url)[:2]==('http','10.100.34.118:8081') and 0<a.size<1024*1024
    r=requests.get(a.url,headers=Session().add_auth_headers({{'Accept-Encoding':'identity'}}),allow_redirects=False,timeout=(15,120))
    r.raise_for_status()
    data=r.content
    assert len(data)==a.size and hashlib.sha256(data).hexdigest()==a.hash
    return json.loads(data)
receipt=verified_json(task.artifacts[key])
slots=verified_json(task.artifacts['four-card-slot-admission'])
assert set(slots)=={{'5','23','32','77'}} and len(set(slots.values()))==4
assert (receipt['unit'],receipt['exit_code'],receipt['gpu_uuid'])==({unit},0,slots['{unit}'])
assert receipt['input_sha256']=={spec['sha256']!r} and receipt['runner_sha256']=={spec['runner_sha256']!r}
assert Task.get_task(task_id={spec['source_task']!r}).artifacts['unit{unit}-event{event}-inputs'].hash==receipt['input_sha256']
"""
    src=src[:begin]+head+src[end:]
    assert 'report=dict(' in src
    src=src.replace('report=dict(', "assert set(receipt['artifacts'])=={'transaction-start.json','terminal.json','prediction.json','audit.json','diagnostic-copy.sqlite'}\nassert all(refs[name]==pin for name,pin in receipt['artifacts'].items())\nreport=dict(",1)
    src=src.replace(expected_output, "with (here/'four-slot-independent-readback.json')")
    compile(src,'readback.py','exec')
    return src


def feature_reader(work, batch_sha):
    source=(work/'verify-units5-23-32-original-features.py').read_text()
    assert digest(source.encode())=='8cc14a366cbcab7f454c2de1a6ee64cc9416856f6b1948ba7879c0e36ac8b329'
    source=source.replace('work = Path(__file__).resolve().parent', 'work = Path(sys.argv.pop(1)).resolve()')
    source=source.replace('{5:272, 23:273, 32:275, 41:275}',repr(dict(CASES)))
    begin=source.index("parser.add_argument('--pinned-3090'")
    end=source.index('headers = ',begin)
    source=source[:begin]+"""parser.add_argument('--task-id', required=True)
arguments=parser.parse_args()
variant='four-slot-'+arguments.task_id
readback_name='four-slot-independent-readback.json'
"""+source[end:]
    source=source.replace("        continue\n    candidate = work", """        existing=json.loads(receipt.read_bytes())
        assert existing['task_id']==arguments.task_id and existing['passed']
        continue
    candidate = work""")
    source=source.replace("    evidence = ", """    if unit==77:
        candidate=work/'unit77-event287-shared-retired-prefix-candidate'
    evidence = """,1)
    source=source.replace("    assert str(task.status)=='completed'", """    assert evidence['diagnostic_readback_passed'] and task.id==arguments.task_id
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BATCH_SHA
    assert f'unit{unit}-slot-terminal' in task.artifacts""")
    source += "\n        assert record['passed'], 'original-feature comparison failed'\n"
    source = 'BATCH_SHA = '+repr(batch_sha)+'\n'+source
    compile(source,'verify_features.py','exec')
    return source


def register_created(output, payload):
    import fcntl
    import os
    import re
    from clearml import Task

    name='V2V units 5 23 32 77 four single-GPU original-feature diagnostics '+digest(payload.encode())[:16]
    template=Task.get_task(task_id='738d5b9b1f264f4aa9041abbf1e014c1')
    image=template.get_base_docker()
    assert str(template.status)=='completed' and 'sha256:e5b249d993f9' in image
    directory_fd=os.open(output,os.O_RDONLY)
    try:
        fcntl.flock(directory_fd,fcntl.LOCK_EX)
        tasks=Task.get_tasks(project_name=template.get_project_name(),task_name='^'+re.escape(name)+'$')
        assert len(tasks)<=1
        task=tasks[0] if tasks else Task.clone(template.id,name=name,parent=template.id)
        assert task.parent==template.id and task.get_base_docker()==image
        if task.data.script.diff!=payload:
            assert str(task.status)=='created' and task.data.script.diff==template.data.script.diff
            task.set_script(diff=payload,entry_point='v2v-four-unit-diagnostics.py',working_dir='.')
        if str(task.status)=='created':
            task.output_uri='http://10.100.34.118:8081'
        task.reload()
        assert task.data.script.diff==payload and task.get_base_docker()==image
        return dict(id=task.id,status=str(task.status),queue='GPU4-3090',name=name,worker_sha256=digest(payload.encode()))
    finally:
        os.close(directory_fd)


def preflight_queue(specs):
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    from datetime import datetime, timezone
    queue='GPU4-3090'
    prefix='10.100.34.27-3090:gpu'
    halves={prefix+'0,1,2,3',prefix+'4,5,6,7'}
    whole=prefix+'0,1,2,3,4,5,6,7'
    workers={w.id:w.to_dict() for w in APIClient().workers.get_all().response}
    assert set(k for k,w in workers.items() if any(q.get('name')==queue for q in w.get('queues',[])))==halves
    now=datetime.now(timezone.utc)
    assert all(0<=(now-workers[k]['last_activity_time']).total_seconds()<120 for k in halves|{whole})
    queue_rows=[q for k in halves|{whole} for q in workers[k]['queues'] if q.get('name') in {queue,'GPU8-3090'}]
    if workers[whole].get('task') or {q['name'] for q in queue_rows}!={queue,'GPU8-3090'} or any(q.get('num_tasks')!=0 for q in queue_rows):
        return []
    idle=sorted(k for k in halves if not workers[k].get('task'))
    if idle:
        for s in specs.values():
            t=Task.get_task(task_id=s['draft_id'])
            assert str(t.status)=='created' and digest(t.data.script.diff.encode())==s['draft_sha256']
    return idle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--queue-preflight',action='store_true')
    parser.add_argument('--register-created',action='store_true')
    a=parser.parse_args()
    if a.register_created and not a.output:
        parser.error('--register-created requires --output')
    template=(Path(__file__).parent/'batch_slots.py').read_text()
    payload,specs,assets=worker(a.work,template)
    sha=digest(payload.encode())
    files={'worker.py':payload,'verify_features.py':feature_reader(a.work,sha)}
    for unit,s in specs.items():
        files[f'readback_unit{unit}.py']=reader(a.work,unit,s,sha)
    info=dict(worker_sha256=sha,inputs=specs,verified_nominal_paths=assets,
              source_copy_and_journal_bytes=sum(s['copy_and_source_bytes'] for s in specs.values()))
    if a.output:
        a.output.mkdir(exist_ok=True)
        for name,data in {**files,'plan.json':json.dumps(info,indent=2)}.items():
            dest=a.output/name
            if dest.exists():
                assert dest.read_bytes()==data.encode()
            else:
                with dest.open('x') as out:out.write(data)
    if a.register_created:
        info['task']=register_created(a.output,payload)
    if a.queue_preflight:
        info['idle_now']=preflight_queue(specs)
    print(json.dumps(info,sort_keys=True))


if __name__=='__main__':
    main()
