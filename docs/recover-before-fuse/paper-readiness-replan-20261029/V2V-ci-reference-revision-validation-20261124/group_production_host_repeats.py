"""Run four source-pinned archival residual checks concurrently on their production host."""
import argparse
import fcntl
import json
from pathlib import Path

from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once

UNITS = (73,74,76,79)
HOST = '10.100.34.130-5090'
RECORD = ROOT/'production-host-four-repeats.json'
GROUP_RECORDS = {UNITS: RECORD}
A100_REPEAT_UNITS = (75, 78)
WORKER = '''
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from clearml import Task
import hashlib, os, shutil

def main():
    task = Task.init()
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert __debug__ and worker in WORKERS and len(os.sched_getaffinity(0)) >= len(MEMBERS)
    assert shutil.disk_usage('/clearml_agent_cache').free > REQUIRED_BYTES
    publication = Lock()
    def run(member):
        n, tid, pin = member
        src = Task.get_task(task_id=tid).data.script.diff
        assert hashlib.sha256(src.encode()).hexdigest() == pin
        assert src.count('task = Task.init()') == src.count('task.mark_completed()') == 1
        class Lane:
            id = task.id
            def upload_artifact(self, key, *args, **kwargs):
                if key == 'direct-ci-worker-admission':
                    key = f'unit{n}-direct-ci-worker-admission'
                with publication:
                    return task.upload_artifact(key,*args,**kwargs)
            def flush(self, **kwargs):
                with publication:
                    return task.flush(**kwargs)
        namespace = dict(__name__='archival_repeat', group_task=Lane())
        src = src.replace('task = Task.init()', 'task = group_task').replace('task.mark_completed()', 'pass')
        exec(compile(src,f'review_unit{n}.py','exec'),namespace)
        assert namespace['UNITS'] == (n,) and namespace['POOLS'] == WORKERS
        namespace['main']()
    with ThreadPoolExecutor(max_workers=len(MEMBERS)) as pool:
        list(pool.map(run,MEMBERS))
    task.flush(wait_for_uploads=True)
    task.mark_completed()

if __name__ == '__main__':
    main()
'''


def specification(c, units=UNITS):
    assert units in GROUP_RECORDS
    from prepare_same_sequence_ci_controls import assignments, controls
    from prepare_direct_ci_batches import CATALOG,CATALOG_SHA
    raw = CATALOG.read_bytes()
    assert digest(raw) == CATALOG_SHA
    rows = {r['unit']:r for r in json.loads(raw)['units']}
    if 79 in units:
        rows[79] = controls()[79]
    members = []
    workers = (HOST+':gpu0,1,2,3', HOST+':gpu4,5,6,7')
    required = 0
    for n in units:
        rec = json.loads((ROOT/f'unit{n}-production-host-task.json').read_bytes())
        t = c.get_task(rec['task'])
        assert t['status']=='created' and t['parent']==rec['parent'] and rec['units']==[n]
        assert rec['production_worker'] in workers and c.get_task(rec['producer'])['last_worker']==rec['production_worker']
        src = t['script']['diff']
        assert digest(src.encode())==rec['source_sha256']
        assert assignments(src,{'UNITS','POOLS'}) == dict(UNITS=(n,),POOLS=workers)
        assert src.count('task = Task.init()') == src.count('task.mark_completed()') == 1
        if not members:
            parent = t
        assert t['container']['image']==parent['container']['image'] and t['script']['requirements']==parent['script']['requirements']
        members.append((n,t['id'],rec['source_sha256']))
        row = rows[n]
        required += row['archive']['bytes']+(row['registered_db'] if n==79 else row['database'])['bytes']+128*1024**2
    src = f'MEMBERS = {members!r}\nWORKERS = {workers!r}\nREQUIRED_BYTES = {required}\n'+WORKER
    compile(src,'production_host_repeat_group.py','exec')
    return parent,src,dict(units=list(units),members=[list(m) for m in members],parent=parent['id'],source_sha256=digest(src.encode()))


def resolve(c,n,individual):
    groups = [(units, path) for units,path in GROUP_RECORDS.items() if n in units and path.exists()]
    if not groups:
        return individual
    (units, path), = groups
    reg = json.loads(path.read_bytes())
    assert reg['members'][units.index(n)] == [n,individual['id'],digest(individual['script']['diff'].encode())]
    parent,src,fields = specification(c, units)
    group = c.get_task(reg['task'])
    assert reg == dict(fields,task=group['id']) and group['script']['diff']==src
    assert group['parent']==parent['id'] and group['container']['image']==parent['container']['image']
    assert group['script']['requirements']==parent['script']['requirements']
    return group


def dispatch_repeat(c,n,individual,queue,hosts):
    if n in A100_REPEAT_UNITS:
        return None
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job = resolve(c,n,individual)
        return enqueue_on_idle_four(c,job['id'],[queue],pool_hosts=hosts)


def advance(c,dispatch,units=UNITS):
    if units == A100_REPEAT_UNITS:
        print('Units 75 and 78 use their registered A100 repeat.')
        return
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        parent,src,reg=specification(c,units)
        name = 'V2V four production-host archival repeats'
        job=register_derived_task(c,parent,name+' '+reg['source_sha256'][:14],
                                  'production_host_repeat_group.py',src)
        save_once(GROUP_RECORDS[units],encoded(dict(reg,task=job['id'])))
        if dispatch and job['status']=='created':
            print('queue',enqueue_on_idle_four(c,job['id'],pool_hosts={'GPU4-5090':HOST}))
        print(job['id'],job['status'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    parser.add_argument('--units',nargs='+',type=int,default=UNITS)
    args=parser.parse_args()
    advance(ClearML(),args.dispatch,tuple(args.units))
