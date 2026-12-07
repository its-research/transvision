"""Synthetic SDK identity and registration controls; no real Task/byte scan."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

root=Path(__file__).absolute().parent;source=root/'check_sealed_legacy_before_cohort.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('legacy_live_gate_control_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Fake:
    def __init__(self):
        self.id=m.TASK;self.data=SimpleNamespace(last_worker=m.WORKER)
        self.status='stopped';self.calls=0;self.artifacts={}
        for prefix in ('execution','independent-targets','process','log'):
            key=prefix+'-0036';self.artifacts[key]=SimpleNamespace(
                url='http://10.100.34.118:8081/synthetic/'+key,size=123,hash='a'*64)
    def reload(self):self.calls+=1

env=dict(os.environ);task=Fake();snapshot=m.live_snapshot(task,['0036'])
assert task.calls==1 and snapshot['task_status']=='stopped'
observed=dict(task_id=m.TASK,worker_id=m.WORKER,artifacts=copy.deepcopy(snapshot['artifacts']))
m.compare_registered(snapshot,[observed,copy.deepcopy(observed)])
task.status='completed';assert m.live_snapshot(task,['0036'])['task_status']=='completed'
rejected=[]
def no(name,fn):
    try:fn()
    except (AssertionError,KeyError):rejected.append(name)
    else:raise AssertionError(name)
for status in ('in_progress','created','queued','failed'):
    task=Fake();task.status=status
    no('predecessor_'+status,lambda:m.live_snapshot(task,['0036']))
task=Fake();task.id='other';no('wrong_Task',lambda:m.live_snapshot(task,['0036']))
task=Fake();task.data.last_worker='other';no('wrong_worker',lambda:m.live_snapshot(task,['0036']))
task=Fake();task.artifacts['log-0036'].url='http://other.invalid/log'
no('unapproved_destination',lambda:m.live_snapshot(task,['0036']))
for field,value in [('sha256','b'*64),('bytes',124),('url','http://10.100.34.118:8081/changed'),('task_id','other')]:
    changed=copy.deepcopy(observed);changed['artifacts']['execution-0036'][field]=value
    no('registration_'+field,lambda:m.compare_registered(snapshot,[changed]))
for field,value in [('task_id','other'),('worker_id','other')]:
    changed=copy.deepcopy(observed);changed[field]=value
    no('observation_'+field,lambda:m.compare_registered(snapshot,[changed]))
changed=copy.deepcopy(snapshot);changed['source']='producer_report'
no('producer_report_as_live_SDK',lambda:m.compare_registered(changed,[observed]))
assert dict(os.environ)==env
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 synthetic_stopped_completed_live_interface_passed=True,
 synthetic_exact_registration_positive_passed=True,negative_controls=rejected,
 actual_verify_or_original30_recheck_executed=False,actual_SDK_or_network_calls=0,
 original_database_or_archive_read=False,numeric_or_model_execution=False,
 existing_tasks_modified=False,scientific_acceptance=False)
with (root/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
