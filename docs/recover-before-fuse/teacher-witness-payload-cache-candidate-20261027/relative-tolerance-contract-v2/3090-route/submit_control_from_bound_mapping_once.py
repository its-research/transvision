"""Submit the same human-approved CPU control once, only on an admitted free3090 group."""
from pathlib import Path
import datetime,hashlib,importlib.util,json
from clearml import Task
from clearml.backend_api.session import Session
BINDING_SHA='4c3ed16f79faae3a1b842d0a7b7f31bb9610be522600e3b440cfa6afa2faed14'
P=Path(__file__).resolve().parent;ENTRY=P/'control-entry';QUEUE='a42b106a00ce4ac09a42454df7541e89'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'))
def main():
 assert not __import__('sys').flags.optimize
 source=(ENTRY/'bootstrap_control.py').read_text();digest=hashlib.sha256(source.encode()).hexdigest()
 auth=json.loads((ENTRY/'execution-authorization.json').read_text());spec=importlib.util.spec_from_file_location('validate_prepared_control_only',ENTRY/'bootstrap_control.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.validate_authorization(auth,digest)
 binding_path=P/'bound-full8-reference-and-current4-physical-map.json'
 assert sha(binding_path)==BINDING_SHA
 physical=json.loads(binding_path.read_text());assert physical['physical_mapping_binding_qualified_for_runtime_validation'] is True
 assert physical['RAM_disk_NumPy_full_admission_complete'] is False
 for row in physical['historical_registered_sources']:
  local=Path(row['path']);assert sha(local)==row['sha256'];registered=Task.get_task(task_id=row['task_id']);registered.reload();a=registered.artifacts[row['artifact']];assert str(registered.status)=='completed' and a.hash==row['sha256'] and a.size==local.stat().st_size
 current=physical['current_selected4_source'];local=Path(current['path']);assert sha(local)==current['sha256'];partial=json.loads(local.read_text());assert partial['numeric_execution'] is False and partial['resource_admission_passed'] is False
 observed=Task.get_task(task_id=current['task_id']);observed.reload();assert str(observed.status)=='failed' and observed.artifacts[current['artifact']].hash==current['sha256']
 mapping={k:set(v) for k,v in physical['worker_UUID_map'].items()};assert set(mapping)==set(m.WORKERS)|{m.EIGHT} and not (mapping[m.WORKERS[0]]&mapping[m.WORKERS[1]])
 s=Session()
 def free_groups():
  workers=s.send_request('workers','get_all',json={}).json()['data']['workers'];current={r['id']:r for r in workers if r['id'] in mapping};assert set(current)==set(mapping)
  if any(r['id'].startswith('10.100.34.27-3090:') and r.get('task') and r['id'] not in mapping for r in workers):return []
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
 resource={'at':datetime.datetime.now().astimezone().isoformat(),'purpose':'teacher_witness_payload_cache_control','independently_verified_physical_UUID_map':True,'physical_mapping_source_sha256':BINDING_SHA,'physical_mapping_sources':physical['historical_registered_sources']+[physical['current_selected4_source']],'failed_probe_not_reclassified_as_passed':True,'worker_UUID_map':physical['worker_UUID_map'],'allowed_worker_ids':list(m.WORKERS),'execution_authorization_sha256':hashlib.sha256(canonical(auth).encode()).hexdigest()}
 resource_json=canonical(resource);resource_sha=hashlib.sha256(resource_json.encode()).hexdigest();record=P/'control-submission.json'
 if record.exists():
  state=json.loads(record.read_text());assert state['stage']=='created_resource_hold' and not state.get('authorization_consumed_by_submission');task=Task.get_task(task_id=state['task_id']);task.reload();assert str(task.status)=='created'
 else:
  state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'create_requested','entry_sha256':digest,'execution_authorization_sha256':resource['execution_authorization_sha256'],'route_authority':'User: 不排队了，用3090空闲的','physical_mapping_binding_sha256':BINDING_SHA,'runtime_RAM_disk_NumPy_admission_pending_before_numeric':True,'numeric_control_started':False,'authorization_consumed_by_submission':False,'automatic_retry':False}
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
