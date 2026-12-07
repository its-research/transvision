import datetime,hashlib,json
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
TARGET='2642a57055da45d19d817b131d84fac1'
SCORER='7d4d3d5a5b3d4c24a8d45a10345a5a5d'
QUEUE='b4848a934ecc4aa6b48a80e6fc8ec602'
s=Session()
def api(service,action,data):
 r=s.send_request(service,action,json=data);r.raise_for_status();v=r.json();assert v['meta']['result_code']==200,v['meta'];return v['data']
def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--approved-retry',action='store_true');args=parser.parse_args()
 assert args.approved_retry, 'Requires explicit approval after failed preservation'
 assert str(Task.get_task(task_id='996c46f977f744eb9280f27d927c9715').status)=='failed'
 assert not (P/'preservation-retry-submission.json').exists(), 'Already created; inspect recorded task, never duplicate'
 teacher=Task.get_task(task_id=TARGET);scorer=Task.get_task(task_id=SCORER)
 assert str(teacher.status)=='in_progress' and teacher.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
 assert str(scorer.status)=='in_progress' and scorer.data.last_worker=='10.100.34.18-A100:gpu4,5,6,7'
 workers=api('workers','get_all',{})['workers']
 w=[w for w in workers if w['id']=='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'];assert len(w)==1 and not w[0].get('task')
 q=api('queues','get_by_id',{'queue':QUEUE})['queue'];assert not q.get('entries')
 source=(P/'preserve_teacher.py').read_text();compile(source,'preserve_teacher.py','exec')
 prior=Task.get_task(task_id='310e8289968b4856843228f304d8a9ea')
 task=Task.clone(prior,name='teacher3407 authorized replacement raw preservation identity fix CPU only 20261021')
 state=dict(task_id=task.id,target=TARGET,scorer=SCORER,status='created',source_sha256=hashlib.sha256(source.encode()).hexdigest(),created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),queue=QUEUE,GPU_used=False,user_authorized_stop_and_replacement=True)
 (P/'preservation-retry-submission.json').write_text(json.dumps(state,indent=2)+'\n')
 script=prior.data.script.to_dict();script.update(diff=source,entry_point='preserve_teacher.py',repository='',working_dir='.',requirements={'pip':'clearml==2.1.5\nrequests'})
 container=prior.data.to_dict()['container'];container['arguments']='--user 0:0 --pid host --security-opt no-new-privileges --env CUDA_VISIBLE_DEVICES= --env NVIDIA_VISIBLE_DEVICES=void --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1'
 api('tasks','edit',{'task':task.id,'script':script,'container':container})
 task.set_parameters({});task.set_tags(['CPU-only','user-authorized-teacher-replacement-preservation','no-GPU-use'])
 task.reload();assert task.data.script.diff==source and task.data.to_dict()['container']==container
 Task.enqueue(task,queue_id=QUEUE)
 task.reload();state.update(status=str(task.status),enqueued=True);(P/'preservation-retry-submission.json').write_text(json.dumps(state,indent=2)+'\n')
 print(json.dumps(state))
if __name__=='__main__':main()
