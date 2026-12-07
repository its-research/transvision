import datetime,fcntl,hashlib,json,signal
from pathlib import Path
from clearml import Task
from clearml.backend_api.session.client import APIClient
signal.alarm(180)
root=Path(__file__).resolve().parent
review=json.loads((root.parent/'teacher-original-restart-review-20261011.json').read_bytes())
queue='f599c282a8a848d1a0c8d47519a679c3'
api=APIClient()
def rows(result,key):
 r=result.response
 return [x.to_dict() for x in (r if isinstance(r,list) else getattr(r,key))]
def save():
 p=root/'submission.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2,default=str)+'\n');tmp.replace(p)
with (root/'dispatch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (root/'submission.json').exists(),'Prior intent exists: reconcile, do not duplicate'
 ws=rows(api.workers.get_all(last_seen=90),'workers');qs=rows(api.queues.get_all(),'queues')
 subs=[w for w in ws if any(q['id']==queue for q in w.get('queues',[]))]
 assert len(subs)==1 and subs[0]['id']=='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
 before=[e['task'] for q in qs if q['id']==queue for e in q.get('entries',[])]
 assert before==['ab40ed422d2e485c9c638d83b20a11c5','2a656949ec7c4b799a934aa2d47df3d2']
 for w in ws:
  if w['id'].startswith('10.100.34.27-3090:gpu') and w.get('task'):
   assert w['id']==subs[0]['id'] and w['task']['id']=='166327b707434299bc0b09e09cb93b6f'
 parents=[]
 for j in review['jobs']:
  t=Task.get_task(task_id=j['old_task_id']);assert str(t.status)=='stopped'
  assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==j['original_plan']['bootstrap_sha256']
  assert json.loads(t.get_parameters()['General/plan'])==j['original_plan']
  assert t.get_parameters()['General/recipe_sha256']==j['original_recipe_sha256']
  parents.append((j,t))
 state=dict(authority='User explicit: 批准原配置 teacher 重跑',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=[],prior_queue_order=before,scientific_acceptance=False,automatic_failure_retry=False)
 save()
 for j,parent in parents:
  name=f'RBF original final-refit teacher seed{j["seed"]} authorized restart 20261011'
  assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='^'+name+'$')
  t=Task.clone(source_task=parent,name=name)
  job=dict(seed=j['seed'],task_id=t.id,old_task_id=parent.id,status='created',world_size=j['original_world_size'],recipe_sha256=j['original_recipe_sha256'],producer_sha256=j['original_plan']['bootstrap_sha256'],dispatch_gate='after existing 3090 training' if j['seed']==1337 else 'after teacher1337 completed and disjoint qualified four-card admission')
  state['jobs'].append(job);save()
  t.add_tags(['authorized-original-teacher-restart-20261011','independent-teacher-acceptance-pending'])
  t.reload()
  assert t.data.script.to_dict()==parent.data.script.to_dict()
  assert t.data.to_dict()['container']==parent.data.to_dict()['container']
  assert t.get_parameters()==parent.get_parameters()
  assert json.loads(t.get_parameters()['General/plan'])==j['original_plan']
  job['exact_script_container_parameters_verified']=True;save()
 first=Task.get_task(task_id=state['jobs'][0]['task_id'])
 current=[e['task'] for q in rows(api.queues.get_all(),'queues') if q['id']==queue for e in q.get('entries',[])]
 assert current==before,'Queue changed; preserve drafts for reconciliation'
 state['jobs'][0]['status']='enqueue_requested';save()
 Task.enqueue(first,queue_id=queue)
 first.reload();state['jobs'][0]['status']=str(first.status);state['jobs'][0]['queue_id']=queue
 after=[e['task'] for q in rows(api.queues.get_all(),'queues') if q['id']==queue for e in q.get('entries',[])]
 state['verified_queue_order']=after;save()
 assert after==before+[first.id]
 print(json.dumps(state,ensure_ascii=False))
