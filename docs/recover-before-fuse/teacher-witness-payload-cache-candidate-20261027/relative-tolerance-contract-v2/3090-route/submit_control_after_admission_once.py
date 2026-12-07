"""Submit the same human-approved CPU control once, only on an admitted free3090 group."""
from pathlib import Path
import datetime,hashlib,importlib.util,json
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent;ENTRY=P/'control-entry';QUEUE='a42b106a00ce4ac09a42454df7541e89'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'))
def main():
 assert not __import__('sys').flags.optimize
 source=(ENTRY/'bootstrap_control.py').read_text();digest=hashlib.sha256(source.encode()).hexdigest()
 auth=json.loads((ENTRY/'execution-authorization.json').read_text());spec=importlib.util.spec_from_file_location('validate_prepared_control_only',ENTRY/'bootstrap_control.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.validate_authorization(auth,digest)
 probe_state=json.loads((P/'probe-uuid-minor-fix-submission.json').read_text());probe=Task.get_task(task_id=probe_state['task_id']);probe.reload()
 if str(probe.status)!='completed':print(json.dumps({'submitted':False,'reason':'probe_not_completed','probe_status':str(probe.status)}));return
 assert hashlib.sha256(probe.data.script.diff.encode()).hexdigest()==probe_state['source_sha256']
 artifact=probe.artifacts['resource-admission'];report_path=P/'probe-uuid-minor-fix-resource-readback.json';assert sha(report_path)==artifact.hash and report_path.stat().st_size==artifact.size
 report=json.loads(report_path.read_text());assert report['resource_admission_passed'] is True and report['independently_verified_physical_UUID_map'] is True and report['physical_GPU_nonoverlap_verified'] is True
 assert report['numeric_execution'] is False and report['probe_source_sha256']==probe_state['source_sha256'] and report['numpy']=='1.26.4'
 assert report['available_RAM_bytes']>=2*1024**3 and report['work_free_bytes']>=1024**3 and report['work_on_separate_mount'] is True
 mapping={k:set(v) for k,v in report['worker_UUID_map'].items()};assert set(mapping)==set(m.WORKERS)|{m.EIGHT} and not (mapping[m.WORKERS[0]]&mapping[m.WORKERS[1]])
 s=Session()
 def free_groups():
  workers=s.send_request('workers','get_all',json={}).json()['data']['workers'];current={r['id']:r for r in workers if r['id'] in mapping};assert set(current)==set(mapping)
  free=[]
  for candidate in m.WORKERS:
   if current[candidate].get('task'):continue
   clear=True
   for ident,row in current.items():
    if row.get('task') and mapping[ident]&mapping[candidate]:clear=False
   if clear:free.append(candidate)
  queues=s.send_request('queues','get_all',json={}).json()['data']['queues'];queue=next(q for q in queues if q['id']==QUEUE)
  return free if not queue.get('entries') else []
 available=free_groups()
 if not available:print(json.dumps({'submitted':False,'reason':'no_free_nonoverlapping3090_group_or_queue_not_empty'}));return
 resource={'at':datetime.datetime.now().astimezone().isoformat(),'purpose':'teacher_witness_payload_cache_control','independently_verified_physical_UUID_map':True,'physical_mapping_source_sha256':artifact.hash,'physical_mapping_probe_task_id':probe.id,'physical_mapping_probe_source_sha256':probe_state['source_sha256'],'worker_UUID_map':report['worker_UUID_map'],'allowed_worker_ids':list(m.WORKERS),'execution_authorization_sha256':hashlib.sha256(canonical(auth).encode()).hexdigest()}
 resource_json=canonical(resource);resource_sha=hashlib.sha256(resource_json.encode()).hexdigest();record=P/'control-submission.json'
 if record.exists():
  state=json.loads(record.read_text());assert state['stage']=='created_resource_hold' and not state.get('authorization_consumed_by_submission');task=Task.get_task(task_id=state['task_id']);task.reload();assert str(task.status)=='created'
 else:
  state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'create_requested','entry_sha256':digest,'execution_authorization_sha256':resource['execution_authorization_sha256'],'route_authority':'User: 不排队了，用3090空闲的','probe_task_id':probe.id,'probe_resource_report_sha256':artifact.hash,'numeric_control_started':False,'authorization_consumed_by_submission':False,'automatic_retry':False}
  with record.open('x') as f:f.write(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
  task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher original versus cached full8 CPU control3090 20261027',task_type=Task.TaskTypes.testing,packages=['clearml==2.1.2'],docker=m.PLAN['container_image'],add_task_init_call=False,detect_repository=False)
  state.update(task_id=task.id,stage='created_resource_hold')
  record.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
 def save():
  tmp=P/'control-submission.json.tmp';tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');tmp.replace(record)
 task.set_script(diff=source,entry_point='bootstrap_control.py',working_dir='.',binary='python')
 task.set_parameters({'General/entry_sha256':digest,'General/execution_authorization_json':canonical(auth),'General/execution_authorization_sha256':resource['execution_authorization_sha256'],'General/resource_plan_json':resource_json,'General/resource_plan_sha256':resource_sha})
 task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==digest
 with (P/('control-resource-plan-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')).open('x') as f:f.write(json.dumps(resource,indent=2)+'\n')
 if not free_groups():state.update(stage='created_resource_hold',reason='resource_changed_before_enqueue');save();print(json.dumps({'task_id':task.id,'submitted':False,'reason':state['reason']}));return
 state.update(stage='enqueue_requested',authorization_consumed_by_submission=True,queue_id=QUEUE,resource_plan_sha256=resource_sha);save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps({'task_id':task.id,'status':str(task.status),'submitted':True,'worker_queue':'GPU4-3090','numeric_execution_not_yet_proven':True,'teacher_modified':False}),flush=True)
if __name__=='__main__':main()
