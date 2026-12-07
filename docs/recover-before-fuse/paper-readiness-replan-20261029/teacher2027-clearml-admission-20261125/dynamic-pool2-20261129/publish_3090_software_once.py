"""Explicit publication gate; operator host only handles API/text, never tests/SHA."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent.parent/'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML

NAME='teacher2027 dynamic four slots pool2 software admission 3090 once 20261129'
PARENT='41318ec7f8b145fcb0769b5310d0116b'
WORKER='10.100.34.27-3090:gpu4,5,6,7'
QUEUE='a42b106a00ce4ac09a42454df7541e89'
WHOLE='f599c282a8a848d1a0c8d47519a679c3'
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
JOURNAL=ROOT/'software-3090-submission.json'
ENTRY='software_admission_3090_entry.py'


def idle(client):
    workers=client._api('workers.get_all',{})['workers']
    now=datetime.now(timezone.utc)
    rows=[w for w in workers if w['id'].startswith('10.100.34.27-3090:')]
    expected={'10.100.34.27-3090:gpu0,1,2,3',WORKER,'10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'}
    assert {w['id'] for w in rows}==expected and len(rows)==3
    for w in rows:
        age=(now-datetime.fromisoformat(w['last_report_time'])).total_seconds()
        assert 0<=age<=120
        if w['id']!= '10.100.34.27-3090:gpu0,1,2,3':
            assert not w.get('task'), 'target or overlapping whole-machine worker busy'
    ready=[w['id'] for w in workers if not w.get('task') and any(q['id']==QUEUE for q in w.get('queues',[]))]
    assert ready==[WORKER], 'target queue can be claimed by another idle worker'
    queues=client._api('queues.get_all',{'id':[QUEUE,WHOLE]})['queues']
    assert {q['id'] for q in queues}=={QUEUE,WHOLE} and not any(q.get('entries') for q in queues)


def save(state, new=False):
    target=JOURNAL if new else JOURNAL.with_suffix('.next')
    with target.open('x') as stream:
        json.dump(state,stream,indent=2)
        stream.flush();os.fsync(stream.fileno())
    if not new: os.replace(target,JOURNAL)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--approved-source',type=Path,required=True)
    args=parser.parse_args()
    assert args.approved_source.resolve()==(ROOT/ENTRY).resolve()
    program=(ROOT/ENTRY).read_text()
    if JOURNAL.exists():
        raise RuntimeError('attempt already recorded; reconcile, never auto retry')
    client=ClearML()
    # Share the established cross-controller dispatch lock.
    lockpath=ROOT.parent.parent/'V2V-ci-reference-revision-validation-20261124/sample-task-registration.json'
    with lockpath.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        idle(client)
        assert not client._api('tasks.get_all',{'name':'^'+re.escape(NAME)+'$','only_fields':['id']})['tasks']
        parent=client.get_task(PARENT)
        assert parent['status']=='completed' and parent['container']['image']==IMAGE
        state=dict(state='create_requested',name=NAME,entry=ENTRY,bytes=len(program.encode()),
                   requested_worker=WORKER,automatic_retry=False,numerical_started=False)
        save(state,new=True)
        tid=client._api('tasks.clone',{'task':PARENT,'new_task_parent':PARENT,'new_task_name':NAME})['id']
        state.update(task=tid,state='created');save(state)
        script=dict(parent['script'],repository='',branch='',version_num='',tag='',working_dir='.',
                    entry_point=ENTRY,diff=program,binary='python',requirements={'pip':'clearml==2.1.5\nrequests'})
        client._api('tasks.edit',{'task':tid,'script':script})
        task=client._api('tasks.get_by_id',{'task':tid})['task']
        assert task['status']=='created' and task['script']['diff']==program
        assert task['script']['entry_point']==ENTRY and task['container']==parent['container']
        state.update(state='registered',source_byte_readback=True);save(state)
        idle(client)
        state.update(state='enqueue_requested');save(state)
        assert client._api('tasks.enqueue',{'task':tid,'queue':QUEUE})['queued']==1
        state.update(state='submitted',queue=QUEUE);save(state)
        print(json.dumps(state),flush=True)


if __name__=='__main__': main()
