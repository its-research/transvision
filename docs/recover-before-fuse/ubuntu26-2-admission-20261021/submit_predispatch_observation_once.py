"""Single resource observation for authorized downstream scorer; never run scorer."""
import ast,datetime,fcntl,hashlib,json,re
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
HERE=Path(__file__).resolve().parent
NAME='ubuntu26-2 read-only CUDA resource admission 20261021'
QUEUE='9f096a047a6c426fae3650186aebd8ff'
WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
RECORD=HERE/'predispatch-observation-submission.json'

def main():
 s=Session();source=(HERE/'observe_resources.py').read_text();ast.parse(source)
 parent=Task.get_task(task_id='644720b18626441f8949838e9c9729a9');assert str(parent.status)=='completed'
 assert parent.data.to_dict()['container']['image'].endswith('@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb')
 def check():
  r=s.send_request('workers','get_all',json={});r.raise_for_status();now=datetime.datetime.now(datetime.timezone.utc);seen=[]
  for w in r.json()['data']['workers']:
   name=w['id']
   if not name.startswith('ubuntu26-2:gpu'):continue
   cards=set(map(int,name.split(':gpu')[1].split(',')))
   if not cards&{0,1,2,3,4,5,6,7}:continue
   assert not w.get('task'),'overlapping live task'
   assert 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<90
   seen.append(name)
  assert set(seen)=={WORKER,'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
  r=s.send_request('queues','get_all',json={'id':[QUEUE,'fba9d89ec29e485a9f35df12dd7639ad']});r.raise_for_status();q=r.json()['data']['queues'];assert len(q)==2 and all(not item.get('entries') for item in q)
  return {'checked_at':now.isoformat(),'overlapping_workers':seen}
 with (HERE/'predispatch-observation-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not RECORD.exists(),'existing attempt: inspect, never duplicate'
  assert not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+re.escape(NAME)+'$')
  state=dict(status='create_requested',task_id=None,source_sha256=hashlib.sha256(source.encode()).hexdigest(),authority='User 2026-10-21 explicitly requested ubuntu26-2 also be used and clarified ClearML runtime; necessary read-only CUDA-visible resource admission, no replay or tensor workload',teacher_modified=False,production_modified=False,automatic_retry=False,scorer_started=False,worker=WORKER,resources=check())
  def save():RECORD.write_text(json.dumps(state,indent=2)+'\n')
  save();t=Task.clone(source_task=parent,name=NAME);state.update(task_id=t.id,status='created');save()
  script=parent.data.script.to_dict();script.update(repository='',entry_point='observe_resources.py',working_dir='.',diff=source)
  r=s.send_request('tasks','edit',json={'task':t.id,'script':script});r.raise_for_status();assert r.json()['meta']['result_code']==200
  t.set_parameters({'General/resource_observation_only':True,'General/source_sha256':state['source_sha256'],'General/expected_worker':WORKER});t.set_tags(['full5979-resource-observation','no-tensor-workload','no-teacher-mutation'])
  t.reload();assert t.data.script.diff==source and t.data.to_dict()['container']==parent.data.to_dict()['container']
  state['resources']=check();state['status']='enqueue_requested';save();Task.enqueue(t,queue_id=QUEUE);t.reload();state['status']=str(t.status);save();print(json.dumps(state))
if __name__=='__main__':main()
