"""Synthetic SDK failures only; no network, models, live Task or actual upload."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).absolute().parent
source=ROOT/'publish_single_pass_sequence_outputs.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('publisher_software_control_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class FakeTask:
    def __init__(self,mode=None):
        self.id='synthetic-not-a-real-Task';self.status='in_progress'
        self.output_uri=m.FILES.rstrip('/')
        self.data=SimpleNamespace(last_worker=m.WORKER);self.artifacts={};self.mode=mode;self.calls=0
    def reload(self):pass
    def upload_artifact(self,key,*,artifact_object,wait_on_upload):
        assert wait_on_upload is True;self.calls+=1
        p=Path(artifact_object);item=m.pin(p)
        if self.mode=='upload_failure':return False
        self.artifacts[key]=SimpleNamespace(size=item['bytes'],hash=item['sha256'],url=m.FILES+key)
        if self.mode=='wrong_hash':self.artifacts[key].hash='0'*64
        if self.mode=='wrong_destination':self.artifacts[key].url='http://other.invalid/'+key
        if self.mode=='changed_bytes':p.write_bytes(b'changed after upload')
        if self.mode=='Task_terminal':self.status='completed'
        return True

def fixture(mode=None):
    root=Path(tempfile.mkdtemp(prefix='synthetic-publisher-',dir=ROOT));attempt=root/'attempt';attempt.mkdir()
    rows=[]
    for i,name in enumerate(sorted(m.REQUIRED)):
        p=root/('original-'+str(i));p.write_bytes(('synthetic '+name).encode())
        rows.append(dict(path=name,artifact_key='single-pass-0000-'+name.replace('/','--'),**m.pin(p)))
    inventory=dict(kind='teacher_single_pass_original_file_publication_inventory_v1',
                   sequence_id='0000',upload_performed=False,files=rows)
    task=FakeTask(mode);expected=dict(task_id=task.id,worker_id=m.WORKER,
                                   concrete_outer_publication_authority_verified=True)
    return task,inventory,expected,attempt

t,i,e,p=fixture();before={r['source_path']:Path(r['source_path']).read_bytes() for r in i['files']}
r=m.publish(t,i,e,p);assert t.calls==11 and len(r['registered'])==11
assert all(Path(k).read_bytes()==v for k,v in before.items())
assert r['scientific_acceptance'] is False and r['whole_Task_completed'] is False
rejected=[]
def reject(name,edit=None,mode=None):
    t,i,e,p=fixture(mode)
    if edit:edit(t,i,e,p)
    try:m.publish(t,i,e,p)
    except (AssertionError,KeyError,FileExistsError):
        rejected.append(name)
        if t.calls:assert (p/'publication-failure.json').is_file()
    else:raise AssertionError('accepted '+name)
reject('no_outer_publication_authority',lambda t,i,e,p:e.update(concrete_outer_publication_authority_verified=False))
reject('wrong_Task',lambda t,i,e,p:e.update(task_id='other'))
reject('wrong_worker',lambda t,i,e,p:setattr(t.data,'last_worker','other'))
reject('unapproved_output_URI_before_upload',lambda t,i,e,p:setattr(t,'output_uri','http://other.invalid/'))
reject('missing_output_URI_before_upload',lambda t,i,e,p:setattr(t,'output_uri',None))
reject('same_prefix_wrong_host_before_upload',lambda t,i,e,p:setattr(t,'output_uri','http://10.100.34.118:8081.other.invalid/'))
reject('already_terminal',lambda t,i,e,p:setattr(t,'status','completed'))
reject('missing_output',lambda t,i,e,p:i['files'].pop())
reject('wrong_saved_SHA',lambda t,i,e,p:i['files'][0].update(sha256='0'*64))
reject('duplicate_key',lambda t,i,e,p:i['files'][0].update(artifact_key=i['files'][1]['artifact_key']))
reject('existing_registration',lambda t,i,e,p:t.artifacts.update({i['files'][0]['artifact_key']:object()}))
reject('consumed_publication_slot',lambda t,i,e,p:(p/'publication-request.json').write_text('{}'))
for mode in ('upload_failure','wrong_hash','wrong_destination','changed_bytes','Task_terminal'):
    reject(mode,mode=mode)
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 synthetic_original_file_publication_positive_passed=True,negative_controls=rejected,
 actual_network_calls=0,actual_ClearML_uploads=0,actual_numeric_or_model_execution=False,
 existing_tasks_modified=False,scientific_acceptance=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
