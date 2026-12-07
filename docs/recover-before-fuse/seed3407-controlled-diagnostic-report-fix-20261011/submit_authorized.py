import ast,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from clearml import Task
from clearml.backend_api.session.client import APIClient
root=Path(__file__).resolve().parent
journal=root/'submission.json'
assert not journal.exists(), 'Submission already recorded; inspect before any retry'
checks=json.loads((root/'submission-checks.json').read_text())
for name,digest in checks['source_hashes'].items():
 raw=(root/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==digest;ast.parse(raw)
plan=json.loads((root/'plan.json').read_text());source=(root/'bootstrap.py').read_text()
assert plan['seed']==3407 and plan['world_size']==4
assert plan['bootstrap_sha256']==hashlib.sha256(source.encode()).hexdigest()
api=APIClient()
def workers():
 r=api.workers.get_all(last_seen=600).response
 return [w.to_dict() for w in (r if isinstance(r,list) else r.workers)]
def capacity():
 rows=workers();
 now=datetime.now(timezone.utc)
 for w in rows:
  if w['id'].startswith('10.100.34.18-A100:gpu'):
   stamp=datetime.fromisoformat(str(w['last_activity_time']).replace('Z','+00:00'));assert 0<=(now-stamp).total_seconds()<90
   cards=set(map(int,w['id'].split(':gpu')[1].split(',')))
   assert not (cards & {4,5,6,7} and w.get('task')), 'Physical A100 GPU4-7 overlap'
 free=[w for w in rows if w['id']=='10.100.34.18-A100:gpu4,5,6,7' and not w.get('task')]
 assert len(free)==1
 assert not any(w.get('task') for w in rows if w['id']=='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7')
 return free[0]
capacity()
assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='^RBF recovery-off seed3407 controlled first104 report assertion fix 4xA100 20261011$'), 'Existing task; reconcile'
parent=Task.get_task(task_id='4b153c2d129e4ea1bf2fd78f8e528623');assert str(parent.status)=='failed'
container=parent.data.to_dict()['container']
t=Task.create(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='RBF recovery-off seed3407 controlled first104 report assertion fix 4xA100 20261011',task_type=Task.TaskTypes.inference,binary='python')
record={'task_id':t.id,'parent_failed_task_id':parent.id,'user_authorization':'批准修正报告后重跑诊断','created_at':datetime.now(timezone.utc).isoformat(),'status':'created','queue_id':'9350f33af13a448da8339eb7bea52fdf','source_hashes':checks['source_hashes'],'scientific_acceptance':False}
def save():journal.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
save()
t.output_uri='http://10.100.34.118:8081'
t.set_script(repository='',branch='',commit='',working_dir='.',entry_point='bootstrap.py',diff=source)
t.set_packages(['clearml==2.1.2'])
t.set_base_docker(container['image'],docker_arguments=container['arguments'])
canonical=json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
t.set_parameters({'plan':canonical.decode(),'recipe_sha256':hashlib.sha256(canonical).hexdigest(),'diagnostic_only':True,'seed':3407,'world_size':4,'paper_performance_complete':False})
t.add_tags(['Recover-Before-Fuse','controlled-diagnostic','seed3407','first104','4xA100','not-scientific-acceptance'])
t.reload();assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==plan['bootstrap_sha256']
capacity()
record['status']='enqueue_requested';save()
Task.enqueue(t,queue_id=record['queue_id'])
t.reload();record['status']=str(t.status);save();print(json.dumps(record,ensure_ascii=False))
