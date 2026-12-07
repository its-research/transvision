from pathlib import Path
import ast,datetime,fcntl,hashlib,importlib.util,json,tarfile
P=Path(__file__).resolve().parent
G=P.parent/'3090-whole-and-5090-rear-admission-20261028'/'submit_resource_inventory_once.py'
spec=importlib.util.spec_from_file_location('route_guard',G);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
from clearml import Task
from clearml.backend_api.session import Session

def main():
 plan=json.loads((P/'feasibility-plan.json').read_text());source=(P/'check_batch_feasibility.py').read_text();ast.parse(source)
 sha=hashlib.sha256(source.encode()).hexdigest();assert sha==plan['entry_sha256']
 local=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026/job')
 for name,expected in plan['source_files'].items():
  b=(local/name).read_bytes();assert len(b)==expected['bytes'] and hashlib.sha256(b).hexdigest()==expected['sha256']
 session=Session()
 def api(service,action,args):
  r=session.send_request(service,action,json=args);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
 route=g.SPECS['5090'];record=P/'batch-feasibility-submission.json'
 with (P/'dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not record.exists(),'No duplicate or automatic retry'
  workers=api('workers','get_all',{'last_seen':120})['workers'];snapshot=g.guard(workers,route)
  front=next(x for x in snapshot if x['worker'].endswith(':gpu0,1,2,3'));assert front['task'],'Shared queue requires front group busy at dispatch'
  queues=api('queues','get_all',{})['queues'];assert not next(q for q in queues if q['id']==route['queue']).get('entries')
  parent=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');assert str(parent.status)=='completed'
  pub=Task.get_task(task_id=plan['registered_job_task']);assert str(pub.status)=='completed';art=pub.artifacts['paired-runtime-job'];assert art.hash==plan['job_sha256'] and art.size==plan['job_bytes']
  state={'at':datetime.datetime.now().astimezone().isoformat(),'authority':plan['authority'],'scope':plan['scope'],'task_id':None,'stage':'create_requested','source_sha256':sha,'plan':plan,'resource_snapshot':snapshot,'parent_task':parent.id,'container':parent.data.to_dict()['container'],'automatic_retry':False,'full46_execution':False,'existing_tasks_modified':False}
  def save():record.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
  with record.open('x') as f:json.dump(state,f,ensure_ascii=False,indent=2)
  task=Task.clone(source_task=parent,name='RBF5090rear4 frozen CUDA batch128-64-32-16 feasibility 20261028');state.update(task_id=task.id,stage='created');save()
  script=parent.data.script.to_dict();script.update(repository='',entry_point='check_batch_feasibility.py',working_dir='.',diff=source)
  api('tasks','edit',{'task':task.id,'script':script});task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True),'General/entry_sha256':sha});task.set_tags(['synthetic-batch-feasibility','5090-rear4','frozen-runtime','one-shot','no-model','no-full46']);task.output_uri='http://10.100.34.118:8081';task.reload()
  assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container']
  final=g.guard(api('workers','get_all',{'last_seen':120})['workers'],route);assert next(x for x in final if x['worker'].endswith(':gpu0,1,2,3'))['task'];state['final_resource_snapshot']=final
  state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=route['queue']);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps({'task':task.id,'status':str(task.status),'record':str(record)}),flush=True)
if __name__=='__main__':main()
