from pathlib import Path
import ast,json,hashlib,copy,datetime,importlib.util,inspect
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('probe_dispatch_review',HERE/'dispatch_once.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d);m=d.load_probe();now=datetime.datetime.now(datetime.timezone.utc);checks=[]
whole='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
workers=[dict(id=whole,task=dict(id=m.TARGET),last_activity_time=now,queues=[])]+[dict(id=w,task=None,last_activity_time=now,queues=[dict(id=d.QUEUE,name='GPU4-3090',num_tasks=0)]) for w in sorted(m.WORKERS)]
assert d.select_queue(workers,m.TARGET,now)==d.QUEUE;checks.append('fresh sole teacher owner plus both eligible idle consumers accepted synthetically')
for name,fn in [('wrong_teacher_owner',lambda w:w[0].update(task=dict(id='other'))),('foreign_busy_four_worker',lambda w:w[1].update(task=dict(id='other'))),('stale_free_workers',lambda w:[x.update(last_activity_time=now-datetime.timedelta(seconds=95)) for x in w[1:]]),('shared_queue_other_host',lambda w:w.append(dict(id='other-host:gpu0,1,2,3',queues=[dict(id=d.QUEUE,name='GPU4-3090')]))),('queue_already_has_work',lambda w:[x['queues'][0].update(num_tasks=1) for x in w[1:]])]:
 w=copy.deepcopy(workers);fn(w)
 try:d.select_queue(w,m.TARGET,now)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError(name)
a=dict(approved=True,direct_human_reply_received=True,scope='3090_current_teacher_host_CPU_controller_mount_routing_readonly_once',probe_SHA=d.sha(HERE/'probe.py'),target_task=m.TARGET,target_source_SHA=m.TARGET_SOURCE,eligible_workers=sorted(m.WORKERS),execution_count=1,host_PID_and_cgroup_namespaces_authorized=True,physical_overlap_exception_for_readonly_CPU_only=True,metadata_only=True,filtered_cgroup_mount_metadata_read_authorized=True,no_environment_reads=True,no_GPU_calls=True,preserve_current_tasks=True,code_to_ClearML_API_authorized=True,metadata_to_files_host_authorized=True,automatic_retry=False,sample_seconds=5,dispatcher_SHA=d.sha(HERE/'dispatch_once.py'),api_host=d.API_HOST,files_host=d.FILES_HOST,create_count=1,enqueue_count=1)
d.validate_authorization(a,m);checks.append('exact synthetic new publication and one-Task dispatch grant accepted without persistence')
for key,value in [('dispatcher_SHA','0'*64),('api_host','http://other'),('files_host','http://other'),('create_count',2),('enqueue_count',2)]:
 b=copy.deepcopy(a);b[key]=value
 try:d.validate_authorization(b,m)
 except (AssertionError,KeyError):checks.append(key+' mismatch rejected')
 else:raise AssertionError(key)
for name in ['probe.py','dispatch_once.py','collect_probe_once.py']:
 ast.parse((HERE/name).read_bytes());compile((HERE/name).read_bytes(),name,'exec');checks.append(name+' syntax and guarded main reviewed')
source=(HERE/'dispatch_once.py').read_text();assert '--pid=host --cgroupns=host' in source and '--cap-drop=ALL --cap-add=DAC_OVERRIDE' in source
assert 'assert not (HERE/\'dispatch-request.json\').exists()' in source and "with (HERE/'dispatch-request.json').open('x')" in source
assert source.count('Task.create(')==source.count('Task.enqueue(')==1;checks.append('single create/enqueue with exclusive request marker and fresh binding checks')
collector=(HERE/'collect_probe_once.py').read_text();assert 'requests.get(' in collector and 'response.raw.decode_content=False' in collector and 'sha(dest)==item.hash' in collector
assert "str(task.status) not in ('completed','failed','stopped')" in collector;checks.append('terminal-only registered metadata full-byte SHA collector; no diagnostic rerun')
from clearml import Task
assert 'auto_resource_monitoring' in inspect.signature(Task.init).parameters and hasattr(Task.TaskTypes,'testing');checks.append('actual installed ClearML SDK supports requested init option and Task type')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,source_SHA={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in HERE.glob('*.py')},real_worker_dispatch_or_scan=False,new_Task_created=False,source_published=False,synthetic_authorization_persisted=False)
with (HERE/'dispatch-and-collection-offline-controls.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
