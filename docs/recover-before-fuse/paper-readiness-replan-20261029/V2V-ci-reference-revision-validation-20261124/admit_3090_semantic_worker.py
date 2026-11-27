"""Check the actual four-card 3090 container and its scratch mount for semantic verification."""
import argparse
import ast
import json
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once

POOLS = {'GPU4-3090':'10.100.34.27-3090'}
WORKER = """
from pathlib import Path
from clearml import Task
import os, shutil, sys, tempfile
import torch

def main():
    task = Task.init()
    worker = os.environ['CLEARML_WORKER_ID']
    cards = worker.split(':gpu')[-1]
    assert worker in ('10.100.34.27-3090:gpu0,1,2,3', '10.100.34.27-3090:gpu4,5,6,7')
    assert sys.version_info[:2] == (3,12) and torch.cuda.device_count() == 4
    names = []
    for ordinal in range(4):
        name = torch.cuda.get_device_name(ordinal)
        assert '3090' in name and torch.ones(1, device=f'cuda:{ordinal}').item() == 1
        names.append(name)
    root = Path('/clearml_agent_cache')
    mount = require_native_production_mount(root, Path('/proc/self/mountinfo').read_text())
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp)/'probe'
        p.write_bytes(b'V2V')
        assert p.read_bytes() == b'V2V'
    free = shutil.disk_usage(root).free
    assert task.upload_artifact('semantic-worker-admission',dict(worker=worker,cards=cards,devices=names,
        cache_mount=mount,free_bytes=free,passes_current_worker_space_gate=free>454501766510+10*1024**3),
        wait_on_upload=True)

if __name__=='__main__':main()
"""


def quartet_available(c, worker):
    """Recheck container admission after a recorded bootstrap failure."""
    incident = ROOT/'raw-3090-post-failure-admission.json'
    if not incident.exists():
        return True
    record = json.loads(incident.read_bytes())
    assert record['worker']==worker
    primary = json.loads((ROOT/'revised-3090-admission-task.json').read_bytes())
    assert record['parent']==primary['task']
    original = c.get_task(primary['task'])
    guard = "assert worker in ('10.100.34.27-3090:gpu0,1,2,3', '10.100.34.27-3090:gpu4,5,6,7')"
    src = original['script']['diff']
    assert digest(src.encode())==primary['source_sha256'] and src.count(guard)==1
    expected = src.replace(guard,'assert worker == '+repr(worker))
    assert digest(expected.encode())==record['source_sha256']
    probe = c.get_task(record['task'])
    assert probe['parent']==original['id'] and probe['script']['diff']==expected
    followups = sorted(ROOT.glob('3090-readmission-*.json'))
    for path in followups:
        followup = json.loads(path.read_bytes())
        assert followup['incident']==record['task'] and followup['source_sha256']==record['source_sha256']
        check = c.get_task(followup['task'])
        assert check['parent']==record['task'] and check['script']['diff']==expected
        if check.get('created','')>probe.get('created',''):
            probe=check
    if probe['status']!='completed':
        return False
    assert probe['container']['image']==original['container']['image'] and probe['last_worker']==worker
    from prepare_control_census import metadata_for
    art=metadata_for(probe,'semantic-worker-admission')
    data=c.read_artifact(art)
    assert digest(data)==art['hash'] and len(data)==art['content_size']
    result=json.loads(data)
    return (result['worker']==worker and result['devices']==['NVIDIA GeForce RTX 3090']*4
            and result['passes_current_worker_space_gate'] is True)


def recheck(c, repair):
    incident=json.loads((ROOT/'raw-3090-post-failure-admission.json').read_bytes())
    worker=incident['worker']
    if quartet_available(c,worker):
        print('post-failure quartet admission already verified');return
    parent=c.get_task(incident['task'])
    src=parent['script']['diff']
    assert digest(src.encode())==incident['source_sha256'] and parent['status']=='failed'
    workers=c._api('workers.get_all',{})['workers']
    listeners=[w for w in workers if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))]
    matches=[w for w in listeners if w['id']==worker]
    if len(matches)!=1 or {w['id'] for w in listeners if not w.get('task')}!={worker}:
        print('waiting for the identified 3090 quartet');return
    agent=matches[0]
    from datetime import datetime
    if not repair and datetime.fromisoformat(agent['register_time']) <= datetime.fromisoformat(parent['completed']):
        # A different container may have started successfully without restarting the agent.
        import re
        try:
            recent=c._api('tasks.get_all',dict(project=[parent['project']],
                          _any_={'pattern':'^'+re.escape(worker)+'$','fields':['last_worker']},
                          status=['completed'],page_size=250,only_fields=['id','started','last_worker']))['tasks']
        except TimeoutError:
            print('later container history temporarily unavailable');return
        witnesses=[]
        for candidate in recent:
            if candidate.get('last_worker')!=worker or not candidate.get('started'):
                continue
            if datetime.fromisoformat(candidate['started'])<=datetime.fromisoformat(parent['completed']):
                continue
            check=c.get_task(candidate['id'])
            if check.get('container',{}).get('image')==parent['container']['image'] and check.get('execution',{}).get('artifacts'):
                witnesses.append(check)
        if not witnesses:
            print('same worker registration; no later successful container found');return
        repair='ClearML container '+witnesses[0]['id']
    identity=dict(incident=parent['id'],registration=agent['register_time'],repair=repair)
    pin=digest(encoded(identity))
    probe=register_derived_task(c,parent,'V2V 3090 quartet container readmission '+pin[:14],
                                parent['script']['entry_point'],src)
    save_once(ROOT/f'3090-readmission-{pin[:14]}.json',encoded(dict(identity,task=probe['id'],source_sha256=digest(src.encode()))))
    print(probe['id'],probe['status'])
    if probe['status']=='created':
        print('queue',enqueue_on_idle_four(c,probe['id'],pool_hosts=POOLS))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--recheck',action='store_true',help='Check the failed quartet after a worker re-registration.')
    ap.add_argument('--repair',help='Identify a confirmed host repair if the worker registration stayed the same.')
    args=ap.parse_args()
    c = ClearML()
    if args.recheck or args.repair:
        recheck(c,args.repair)
        return
    registered = json.loads((ROOT/'revised-conditional-action-task.json').read_bytes())
    parent = c.get_task(registered['task'])
    original = parent['script']['diff']
    assert digest(original.encode()) == registered['source_sha256']
    mount, = [n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name=='require_native_production_mount']
    source = ast.get_source_segment(original, mount) + '\n' + WORKER
    compile(source,'admit_3090.py','exec')
    pin = digest(source.encode())
    t = register_derived_task(c,parent,'V2V revised acceptance 3090 container admission '+pin[:14], 'admit_3090.py', source)
    save_once(ROOT/'revised-3090-admission-task.json',encoded(dict(task=t['id'], source_sha256=pin, parent=parent['id'])))
    print(t['id'],t['status'], enqueue_on_idle_four(c,t['id'],pool_hosts=POOLS) if t['status']=='created' else '')


if __name__=='__main__':main()
