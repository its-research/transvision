"""Run each frozen reader after its own registered slot terminal arrives."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def watch(work, output, task_id, unit):
    from clearml import Task
    plan=json.loads((output/'plan.json').read_bytes())
    task=Task.get_task(task_id=task_id)
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==plan['worker_sha256']
    spec=plan['inputs'][str(unit)]
    event=spec['event']
    candidate=(f'unit{unit}-event{event}-materialized-prefix-candidate' if unit!=77
               else 'unit77-event287-shared-retired-prefix-candidate')
    receipt=work/candidate/'four-slot-independent-readback.json'
    print('Waiting for slot terminal',unit,task_id,flush=True)
    key=f'unit{unit}-slot-terminal'
    while key not in task.artifacts:
        if str(task.status) not in ('created','queued','in_progress'):
            raise RuntimeError(f'unit {unit} has no terminal in batch status {task.status}')
        time.sleep(20)
        task.reload()
    # The original readers use /dev/shm for one complete SQLite copy.
    with (output/'readback-space.lock').open('a') as storage:
        fcntl.flock(storage.fileno(),fcntl.LOCK_EX)
        if not receipt.exists():
            subprocess.run([sys.executable,'-Bu',str(output/f'readback_unit{unit}.py'),str(work),task_id],check=True)
        evidence=json.loads(receipt.read_bytes())
        assert evidence['task_id']==task_id and evidence['diagnostic_readback_passed']
        subprocess.run([sys.executable,'-Bu',str(output/'verify_features.py'),str(work),
                        '--unit',str(unit),'--task-id',task_id],check=True)
        probe=work/f'unit{unit}-event{event}-four-slot-{task_id}-independent-feature-probe.json'
        result=json.loads(probe.read_bytes())
        assert result['passed'] and result['task_id']==task_id
        assert result['database']==evidence['artifacts']['diagnostic-copy.sqlite']
        print('Independent diagnostic and feature pass',unit,probe,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('task_id')
    p.add_argument('--unit',type=int,choices=(5,23,32,77))
    p.add_argument('--lock-fd',type=int)
    args=p.parse_args()
    work=args.work.resolve()
    output=args.output.resolve()
    if args.unit is not None:
        assert args.lock_fd is not None
        with os.fdopen(args.lock_fd,'a'):
            watch(work,output,args.task_id,args.unit)
        return
    for unit in (5,23,32,77):
        stem=f'watch-{args.task_id}-unit{unit}'
        with (output/(stem+'.lock')).open('a') as lock, (output/(stem+'.log')).open('ab') as log:
            try:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print(unit,'already watching')
                continue
            child=subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(work),str(output),args.task_id,
                                    '--unit',str(unit),'--lock-fd',str(lock.fileno())],
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                   pass_fds=(lock.fileno(),))
            (output/(stem+'.pid')).write_text(str(child.pid))
            print(unit,child.pid)


if __name__=='__main__':
    main()
