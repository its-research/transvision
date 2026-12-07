"""Offline routing/resource rejection tests; fake CUDA and ClearML, no jobs run."""
from pathlib import Path
import copy
import datetime
import importlib.util
import json
import os
import sys
import types
from unittest.mock import patch
from build_candidate import BASE, OUT, sha

sys.dont_write_bytecode=True
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

m=load('routing_candidate',BASE/'split-bootstrap-either-four-20261029.py')
v=load('collection_candidate',BASE/'verify_split_either_four_full46_scope_20261029.py')
now=datetime.datetime.now(datetime.timezone.utc)
front,rear=sorted(m.A100_GROUPS)
plan={'allowed_workers':sorted(m.A100_GROUPS),'admitted_A100_physical_UUIDs':copy.deepcopy(m.A100_GROUPS),'job_unpacked_bytes':16968500}
task_id='a'*32
def workers(selected=None):
    return [{'id':w,'last_activity_time':now.isoformat(),'queues':[{'id':m.A100_QUEUE}] if w in m.A100_GROUPS else [],'task':{'id':task_id} if w==selected else None} for w in (front,rear,m.A100_EIGHT)]

cases=[]
def check(name,func,reject=False):
    try:func()
    except (AssertionError,KeyError,ValueError) as error:
        if not reject:raise
        cases.append({'case':name,'expected':'reject','passed':True,'reason':str(error)})
    else:
        assert not reject,name+' unexpectedly admitted'
        cases.append({'case':name,'expected':'pass','passed':True})

for selected in (front,rear):
    check('dispatch_all_idle_'+selected,lambda:m.validate_worker_ownership(workers(),now))
    check('runtime_actual_claimant_'+selected,lambda s=selected:m.validate_worker_ownership(workers(s),now,s,task_id))
    check('resolve_physical_group_'+selected,lambda s=selected:m.resolve_four_group(plan,s))

def mutation_case(name,mutate,selected=None):
    rows=workers(selected);mutate(rows)
    check(name,lambda:m.validate_worker_ownership(rows,now,selected,task_id if selected else None),True)

mutation_case('dispatch_eight_busy',lambda r:r[2].update(task={'id':'other'}))
mutation_case('dispatch_front_busy',lambda r:r[0].update(task={'id':'other'}))
mutation_case('dispatch_rear_busy',lambda r:r[1].update(task={'id':'other'}))
mutation_case('runtime_eight_became_busy',lambda r:r[2].update(task={'id':'other'}),front)
mutation_case('runtime_opposite_became_busy',lambda r:r[1].update(task={'id':'other'}),front)
mutation_case('runtime_wrong_claimant_task',lambda r:r[0].update(task={'id':'other'}),front)
mutation_case('missing_eight_worker',lambda r:r.pop())
mutation_case('duplicate_four_worker',lambda r:r.append(copy.deepcopy(r[0])))
mutation_case('unknown_A100_worker',lambda r:r.append(dict(r[0],id='10.100.34.18-A100:gpu1,2,3,4')))
mutation_case('foreign_host_on_shared_queue',lambda r:r.append(dict(r[0],id='different-host:gpu0,1,2,3')))
mutation_case('stale_worker_120s',lambda r:r[0].update(last_activity_time=(now-datetime.timedelta(seconds=120)).isoformat()))
mutation_case('future_worker_clock',lambda r:r[0].update(last_activity_time=(now+datetime.timedelta(seconds=1)).isoformat()))
mutation_case('changed_four_queue',lambda r:r[0].update(queues=[]))
check('unknown_claimant_rejected',lambda:m.resolve_four_group(plan,m.A100_EIGHT),True)
bad=copy.deepcopy(plan);bad['admitted_A100_physical_UUIDs'][front][0]=m.A100_GROUPS[rear][0]
check('tampered_plan_UUID_rejected',lambda:m.resolve_four_group(bad,front),True)

def admission(selected,**changes):
    rows=workers(selected)
    memory=changes.get('memory',64*1024**3)
    ids=changes.get('ids',m.A100_GROUPS[selected])
    props=[types.SimpleNamespace(uuid=x,name=changes.get('name','NVIDIA A100-SXM4-40GB'),total_memory=changes.get('VRAM',39*1024**3)) for x in ids]
    torch=types.ModuleType('torch');torch.__version__='2.6.0+cu124';torch.version=types.SimpleNamespace(cuda='12.4')
    torch.cuda=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:len(props),get_device_properties=lambda i:props[i],get_device_capability=lambda i:changes.get('capability',(8,0)))
    teacher=types.SimpleNamespace(status='completed',data=types.SimpleNamespace(last_worker=front),reload=lambda:None,get_parameters=lambda:{'General/plan':json.dumps({'admitted_worker_GPU_UUIDs':m.A100_GROUPS})})
    clearml=types.ModuleType('clearml');clearml.Task=types.SimpleNamespace(get_task=lambda **kwargs:teacher)
    session=types.ModuleType('clearml.backend_api.session')
    response=types.SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'meta':{'result_code':200},'data':{'workers':rows}})
    session.Session=lambda:types.SimpleNamespace(send_request=lambda *args,**kwargs:response)
    original_read=Path.read_text
    def read(p,*args,**kwargs):
        if str(p)=='/proc/meminfo':return 'MemAvailable: '+str(memory//1024)+' kB\nSwapFree: 0 kB\n'
        return original_read(p,*args,**kwargs)
    free=changes.get('free',m.POST_INPUT_FREE+3249817600+1791255+16968500)
    with patch.dict(sys.modules,{'torch':torch,'clearml':clearml,'clearml.backend_api.session':session}),patch.dict(os.environ,{'CLEARML_WORKER_ID':selected}),patch.object(m.subprocess,'check_output',return_value=changes.get('compute_apps','')),patch.object(os,'sched_getaffinity',return_value=set(range(changes.get('CPUs',32))),create=True),patch.object(m.shutil,'disk_usage',return_value=types.SimpleNamespace(free=free)),patch.object(Path,'read_text',read):
        return m.admit(types.SimpleNamespace(id=task_id),plan,Path('/fake-workspace'))

resources={}
for selected in (front,rear):
    resources[selected]=admission(selected)
    check('full_mocked_admission_original_floors_'+selected,lambda s=selected:m.validate_claim_resources(plan,s,resources[s]))
    check('final_collected_worker_identity_'+selected,lambda s=selected:v.validate_collected_worker(task_id,resources[s]))
    # Run the unchanged published child environment function against actual claimant identities.
    child=load('frozen_child',BASE.parent/'paired_rank_entry_candidate.py')
    r=resources[selected]
    t=types.ModuleType('torch');t.__version__=r['torch_version'];t.version=types.SimpleNamespace(cuda=r['torch_CUDA_version'])
    t.cuda=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:4,get_device_properties=lambda i,r=r:types.SimpleNamespace(**{k:r['devices'][i][k] for k in ('uuid','name','total_memory')}))
    with patch.dict(sys.modules,{'torch':t}),patch.object(child.platform,'system',return_value='Linux'),patch.object(os,'sched_getaffinity',return_value=set(range(32)),create=True):
        check('unchanged_frozen_child_contract_'+selected,lambda:child.validate_environment(r,'cuda:2'))

for name,params in [('VRAM_below_39GiB',{'VRAM':39*1024**3-1}),('CPU_affinity_below32',{'CPUs':31}),('RAM_below64GiB',{'memory':64*1024**3-1024}),('work_disk_below_floor',{'free':m.POST_INPUT_FREE+3249817600+1791255+16968500-1}),('wrong_SM',{'capability':(12,0)}),('wrong_GPU_model',{'name':'NVIDIA RTX 5090'}),('same_host_wrong_physical_group',{'ids':m.A100_GROUPS[rear]}),('existing_selected_GPU_compute',{'compute_apps':'GPU-'+m.A100_GROUPS[front][0]+', 1234\n'})]:
    check(name,lambda p=params:admission(front,**p),True)

for name,mutate in [('wrong_collector_group',lambda r:r.update(selected_worker=rear)),('tampered_reserved_UUID',lambda r:r.update(reserved_A100_physical_UUIDs=m.A100_GROUPS[front])),('claimant_task_changed',lambda r:r['observed_A100_workers'][0].update(task='other')),('duplicate_worker_evidence',lambda r:r['observed_A100_workers'].append(r['observed_A100_workers'][0])),('false_teacher_binding_label',lambda r:r.update(legacy_teacher_reserved_field_role='current_teacher_location'))]:
    r=copy.deepcopy(resources[front]);mutate(r)
    check(name,lambda r=r:v.validate_collected_worker(task_id,r),True)

# The dispatcher still uses the one existing lock/record and does not consume a retry in these tests.
d=(BASE/'dispatch_split_either_four_once_20261029.py').read_text()
check('single_existing_once_marker_retained',lambda:exec("assert \"REC=C/'authorized-full46-submission.json'\" in d\nassert \"C/'authorized-full46-dispatch.lock'\" in d",{'d':d}))
check('ownership_check_before_create',lambda:exec("assert d.index('routing.validate_worker_ownership(')<d.index(\"stage='create_requested'\")<d.index('Task.clone(')",{'d':d}))
check('original_full_attempt_unsubmitted',lambda:exec("assert not p.exists()",{'p':BASE/'authorized-full46-submission.json'}))
record={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'offline mocked routing and resource rejection controls, not actual Linux/CUDA qualification','passed':len(cases),'cases':cases,'full_numeric_validation_executed':False,'task_created':False,'task_submitted':False,'teacher_modified':False,'original_tolerances_and_source_packages_unchanged':True,'source_files':[{'path':str(p),'sha256':sha(p.read_bytes())} for p in [BASE/'split-bootstrap-either-four-20261029.py',BASE/'dispatch_split_either_four_once_20261029.py',BASE/'collect_split_either_four_outputs_20261029.py',BASE/'verify_split_either_four_full46_scope_20261029.py']]}
with (OUT/'offline-routing-controls.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps({'passed':len(cases),'report':str(OUT/'offline-routing-controls.json'),'all_checks_passed':True,'real_runtime_qualification':False}))
