"""Synthetic authorization/source interface controls; never call prepare."""
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import importlib.util
import json
import os
import tempfile

root=Path(__file__).absolute().parent;source=root/'prepare_single_pass_outer_admission.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('outer_admission_software_control_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
image='synthetic@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
script='synthetic bootstrap source, not a submitted Task'
grant=dict(scope='teacher3407_staged_single_pass_complete_cohort_once',approved=True,
 maximum_attempts=1,execution_authorized=True,result_publication_authorized=True,
 automatic_retry=False,worker_id=m.WORKER,predecessor_task_id=m.TASK,task_id='a'*32,
 parallel_sequences=8,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,manifest_SHA256=m.MANIFEST,
 driver_source_closure_SHA256=m.CLOSURE,admission_dependency_sources=copy.deepcopy(m.PINS),
 runtime_unpacked_bytes=1024,admission_entry_SHA256=hashlib.sha256(raw).hexdigest(),
 bootstrap_script_SHA256=hashlib.sha256(script.encode()).hexdigest(),source_package_SHA256='b'*64)
grant['resource_authority']=dict(task_id=grant['task_id'],worker_id=m.WORKER,
 parallel_sequences=8,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 automatic_retry=False,new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,
 manifest_sha256=m.MANIFEST,source_closure_sha256=m.CLOSURE,frozen_container_reference=image)
env=dict(os.environ);m.validate_authority(grant)
rejected=[]
def reject(name,changed,fn=m.validate_authority):
    try:fn(changed)
    except (AssertionError,KeyError):rejected.append(name)
    else:raise AssertionError(name)
for name,key,value in [
 ('0087_grant_not_full_cohort','scope','teacher3407_native_source_factor_full0087_entry_qualification_once'),
 ('not_approved','approved',False),('multiple_attempts','maximum_attempts',2),
 ('bool_attempt_count','maximum_attempts',True),('no_execution','execution_authorized',False),
 ('no_publication','result_publication_authorized',False),('automatic_retry','automatic_retry',True),
 ('wrong_worker','worker_id','other'),('wrong_predecessor','predecessor_task_id','other'),
 ('same_Task_as_predecessor','task_id',m.TASK),('nonhex_Task','task_id','z'*32),
 ('rewritten_width','parallel_sequences',4),('looser_semantic','semantic_ATOL_RTOL',[1e-7,1e-7]),
 ('looser_factor','factor_ATOL_RTOL',[1e-3,1e-3]),
 ('new_limits','new_CPU_RAM_thread_affinity_or_GPU_limits_added',True),
 ('wrong_manifest','manifest_SHA256','0'*64),('wrong_driver_closure','driver_source_closure_SHA256','0'*64),
 ('unknown_dependency','admission_dependency_sources',{}),('no_runtime_size','runtime_unpacked_bytes',0),
 ('bad_bootstrap_pin','bootstrap_script_SHA256','x'*64)]:
    bad=copy.deepcopy(grant);bad[key]=value;reject(name,bad)
bad=copy.deepcopy(grant);bad['resource_authority']['task_id']='c'*32
reject('resource_Task_not_authorized_Task',bad)
bad=copy.deepcopy(grant);bad['resource_authority']['parallel_sequences']=4
reject('resource_width_not_authorized_width',bad)

class FakeData:
    last_worker=m.WORKER
    script=SimpleNamespace(diff=script)
    def to_dict(self):return {'container':{'image':self.image}}
class FakeTask:
    id='a'*32;status='in_progress'
    output_uri='http://10.100.34.118:8081'
    def __init__(self):self.data=FakeData();self.data.image=image;self.reloads=0
    def reload(self):self.reloads+=1
t=FakeTask();m.current_task_source(t,grant);assert t.reloads==1
for name,edit in [('wrong_current_Task',lambda t:setattr(t,'id','c'*32)),
 ('wrong_current_worker',lambda t:setattr(t.data,'last_worker','other')),
 ('terminal_current_Task',lambda t:setattr(t,'status','completed')),
 ('wrong_current_image',lambda t:setattr(t.data,'image','other')),
 ('wrong_current_output_destination',lambda t:setattr(t,'output_uri','http://other.invalid/')),
 ('missing_current_output_destination',lambda t:setattr(t,'output_uri',None)),
 ('wrong_current_script',lambda t:setattr(t.data,'script',SimpleNamespace(diff='other')))]:
    t=FakeTask();edit(t)
    try:m.current_task_source(t,grant)
    except AssertionError:rejected.append(name)
    else:raise AssertionError(name)
loaded=m.modules();assert set(loaded)==set(m.PINS)
fixture=Path(tempfile.mkdtemp(prefix='synthetic-archive-only-',dir=root))
folder=fixture/('c'*32);folder.mkdir()
archive=folder/'synthetic.tar.gz';payload=b'synthetic opaque bytes, not a real archive';archive.write_bytes(payload)
row=dict(sequence_id='0000',source_task='c'*32,artifact='synthetic',archive_bytes=len(payload),
         archive_sha256=hashlib.sha256(payload).hexdigest(),storage={'members':[{'bytes':10**12}]})
config={'archive_root':str(fixture)}
inventory=m.verified_archive_inventory(config,[row]);assert inventory[0]['sha256']==row['archive_sha256']
resource=loaded['single_pass_whole_host_resource_contract.py']
missing=resource.storage([row],1024,[])
cached=resource.storage([row],1024,['0000'])
assert missing['missing_archive_bytes']==len(payload) and cached['missing_archive_bytes']==0
assert cached['required_free_bytes']==missing['required_free_bytes']-len(payload)
for name,key,value in [('cache_size_mismatch','archive_bytes',len(payload)+1),
                       ('cache_SHA_mismatch','archive_sha256','0'*64),
                       ('cache_path_escape','artifact','../synthetic')]:
    bad=copy.deepcopy(row);bad[key]=value
    try:m.verified_archive_inventory(config,[bad])
    except AssertionError:rejected.append(name)
    else:raise AssertionError(name)
assert dict(os.environ)==env
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 synthetic_concrete_authority_positive_passed=True,
 synthetic_current_Task_source_interface_passed=True,pinned_component_imports_passed=True,
 synthetic_cached_inventory_requires_full_SHA=True,
 unchanged_storage_formula_no_cached_archive_double_count_passed=True,
 negative_controls=rejected,actual_prepare_not_executed=True,
 actual_user_approval_or_live_admission_not_established=True,
 actual_SDK_network_or_child_execution=0,actual_numeric_or_model_execution=False,
 existing_tasks_modified=False,scientific_acceptance=False)
with (root/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
