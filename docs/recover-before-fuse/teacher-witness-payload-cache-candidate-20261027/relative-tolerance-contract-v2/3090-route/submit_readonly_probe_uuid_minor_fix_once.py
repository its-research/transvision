from pathlib import Path
import json,hashlib,datetime
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
QUEUE='a42b106a00ce4ac09a42454df7541e89'
WORKERS=('10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7')
EIGHT='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
def main():
 record=P/'probe-uuid-minor-fix-submission.json';assert not record.exists(),'Inspect existing journal; no automatic duplicate/retry'
 source=(P/'probe_readonly_3090_uuid_minor_fix.py').read_text();digest=hashlib.sha256(source.encode()).hexdigest()
 auth=json.loads((P/'probe-uuid-minor-fix-authorization.json').read_bytes());assert auth['direct_human_approval_received'] is True and auth['scope']=='one_readonly_3090_uuid_device_minor_admission_retry' and auth['probe_source_sha256']==digest
 image=json.loads((P.parent/'teacher-baseline-resource-admission-readback.json').read_bytes())['container_image']
 s=Session();rows=s.send_request('workers','get_all',json={}).json()['data']['workers'];workers={r['id']:r for r in rows if r['id'] in set(WORKERS)|{EIGHT}}
 assert set(workers)==set(WORKERS)|{EIGHT} and not workers[EIGHT].get('task')
 free=[w for w in WORKERS if not workers[w].get('task')];assert free,'No free nonoverlapping3090 four-card worker'
 queues=s.send_request('queues','get_all',json={}).json()['data']['queues'];queue=next(q for q in queues if q['id']==QUEUE);assert not queue.get('entries')
 state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'probe_create_requested','human_route_authority':'User: 不排队了，用3090空闲的','purpose':'read_only_resource_admission_for_already_authorized_CPU_control','source_sha256':digest,'container_image':image,'free_four_card_workers_before_submission':free,'probe_only_no_numeric_execution':True,'control_once_authority_consumed':False,'automatic_retry':False}
 def save():
  tmp=P/'probe-uuid-minor-fix-submission.json.tmp';tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');tmp.replace(record)
 with record.open('x') as f:f.write(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
 try:
  task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher cache CPU control 3090 readonly UUID-minor fix admission 20261027',task_type=Task.TaskTypes.testing,packages=['clearml==2.1.2'],docker=image,add_task_init_call=False,detect_repository=False)
  state.update(task_id=task.id,stage='created');save()
  task.set_script(diff=source,entry_point='probe_readonly_3090_uuid_minor_fix.py',working_dir='.',binary='python');task.set_parameters({'General/probe_scope':'read_only_no_numerical_or_GPU_compute','General/probe_source_sha256':digest});task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==digest
  now=s.send_request('workers','get_all',json={}).json()['data']['workers'];current={r['id']:r for r in now if r['id'] in set(WORKERS)|{EIGHT}}
  assert not current[EIGHT].get('task') and any(not current[w].get('task') for w in WORKERS)
  state.update(stage='enqueue_requested',queue_id=QUEUE);save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',task_status=str(task.status));save();print(json.dumps({'probe_task_id':task.id,'status':str(task.status),'queue':'GPU4-3090','numeric_control_started':False,'existing_tasks_modified':False}),flush=True)
 except BaseException as error:state.update(error_type=type(error).__name__,error_message=str(error),automatic_retry=False);save();raise
if __name__=='__main__':main()
