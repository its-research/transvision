"""User authorized frozen-dependency repair, serial 3090 dispatch after real-training gate."""
import argparse,datetime,fcntl,hashlib,importlib.util,json,re
from pathlib import Path
from clearml import Task
ROOT=Path(__file__).resolve().parent
T=ROOT.parent/'v2v-native-training-3090-transport-candidate-20261011'
spec=importlib.util.spec_from_file_location('deployment',ROOT.parent/'v2v-native-training-3090-deployment-20261011/deploy.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def fleet(owned):
 # The only unbound running tasks excluded are this process's explicitly recorded
 # local input publications: data_processing, no queue, no worker, no GPU launch.
 pubs=json.loads((ROOT/'publication.json').read_bytes())['jobs']
 local_inputs={j['task_id']:j for j in pubs.values() if j.get('task_id')}
 for taskid,j in local_inputs.items():
  t=Task.get_task(task_id=taskid);d=t.data.to_dict()
  assert d['name']==j['name'] and d['type']=='data_processing'
  assert not d.get('last_worker') and not d.get('execution',{}).get('queue')
 now=datetime.datetime.now(datetime.timezone.utc)
 ws=old.rows(old.api.workers.get_all(last_seen=600),'workers');qs=old.rows(old.api.queues.get_all(),'queues');tasks=[]
 for page in range(10):
  part=old.rows(old.api.tasks.get_all(status=['in_progress','queued'],only_fields=['id','status','last_worker','execution.queue'],page=page,page_size=100),'tasks');tasks+=part
  if len(part)<100:break
 else:raise RuntimeError('Incomplete active task inventory')
 subscribers=[w for w in ws if any(q['id']==old.QUEUE for q in w.get('queues',[]))]
 assert len(subscribers)==1 and subscribers[0]['id']==old.WORKER
 for w in ws:
  if w.get('ip')!=old.HOST and not w['id'].startswith(old.HOST+':') and not w['id'].startswith(old.HOST+'-'):continue
  stamp=datetime.datetime.fromisoformat(str(w['last_activity_time']).replace('Z','+00:00'));assert 0<=(now-stamp).total_seconds()<90
  assert not w.get('task') or w['task']['id'] in owned,'3090 worker busy with another task'
 target_queues={q['id'] for q in qs if '3090' in q.get('name','')}
 for q in qs:
  if q['id'] in target_queues:
   for e in q.get('entries') or []:assert e['task'] in owned and q['id']==old.QUEUE
 by_worker={w['id']:w for w in ws}
 for t in tasks:
  if t['id'] in local_inputs:
   assert t['status']=='in_progress' and not t.get('last_worker') and not (t.get('execution') or {}).get('queue')
   continue
  if t['status']=='in_progress':
   assert t.get('last_worker') in by_worker,'Unresolved active worker binding'
   w=by_worker[t['last_worker']]
   if w.get('ip')==old.HOST:assert t['id'] in owned and w['id']==old.WORKER
  q=(t.get('execution') or {}).get('queue');q=q.get('id') if isinstance(q,dict) else q
  if t['status']=='queued' and q in target_queues:assert t['id'] in owned and q==old.QUEUE
 return dict(checked_at=now.isoformat(),workers=[w for w in ws if w.get('ip')==old.HOST],queues=[q for q in qs if q['id'] in target_queues],active_tasks=tasks,local_non_GPU_publication_tasks=list(local_inputs))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('seed',type=int,choices=[1337,2027,3407]);a=ap.parse_args();key=str(a.seed)
 with (ROOT/'dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);journal=ROOT/'submission.json'
  state=json.loads(journal.read_bytes()) if journal.exists() else dict(authority='User 2026-10-11: 批准补齐依赖并按门槛重跑',jobs={},scientific_acceptance=False)
  assert key not in state['jobs'],'Prior intent exists, reconcile rather than duplicate'
  publication=json.loads((ROOT/'publication.json').read_bytes())['jobs'][key]
  ssh_admission=ROOT/'ssh-admitted-inputs.json'
  if ssh_admission.exists() and key in json.loads(ssh_admission.read_bytes())['jobs']:
   publication=json.loads(ssh_admission.read_bytes())['jobs'][key]
  assert publication['status']=='published_and_independently_read_back'
  proofpath=ROOT/publication.get('proof_file',f'seed{a.seed}-registered-input-readback.json');assert old.sha(proofpath)==publication['readback_sha256']
  proof=json.loads(proofpath.read_bytes());assert proof['all_registered_bytes_and_members_verified'] and proof['original_data_and_27_sources_byte_identical']
  assert proof['source_closure_module_count']==29 and proof['CUDA_branch_state_or_priority_source_included'] is False
  recipe=publication['recipe'];assert recipe['cloud_input_admission_sha256']==old.sha(proofpath)
  source=T/'native_identity_v2_transport_candidate.py';assert old.sha(source)==recipe['consumer_sha256']==proof['consumer_sha256']
  assert hashlib.sha256(old.canonical(recipe).encode()).hexdigest()==publication['recipe_sha256']
  assetowner=Task.get_task(task_id=recipe['input_bundle']['task']);assert str(assetowner.status)=='completed'
  asset=assetowner.artifacts['input-bundle'];assert asset.hash==recipe['input_bundle']['sha256'] and asset.size==recipe['input_bundle']['bytes'] and asset.url==proof['registered_url']
  original=next(j for j in json.loads((T/'candidate-recipes.json').read_bytes())['jobs'] if j['seed']==a.seed)
  changed={'input_bundle','input_transport','cloud_input_admission_sha256','bundle_plan_sha256','semantic_training_identity'}
  assert {k:v for k,v in recipe.items() if k not in changed}=={k:v for k,v in original['recipe'].items() if k not in changed}
  if a.seed!=1337:
   gate=json.loads((ROOT/'seed1337-real-training-progress.json').read_bytes());assert gate['actual_training_verified'] is True and gate['task_id']==state['jobs']['1337']['task_id']
   assert str(Task.get_task(task_id=gate['task_id']).status) in ('in_progress','completed')
   if a.seed==3407:assert str(Task.get_task(task_id=state['jobs']['2027']['task_id']).status) in ('queued','in_progress','completed')
  parentid='8156c24cb057439a8eaea2ae37eb2fd3' if a.seed==1337 else original['failed_parent_task']
  parent=Task.get_task(task_id=parentid);assert str(parent.status)=='failed'
  docker=parent.data.to_dict()['container'];assert docker['image']==old.IMAGE
  owned={j['task_id'] for j in state['jobs'].values() if j.get('task_id')};snapshot=fleet(owned)
  name=f'V2V native corrected-target joint identity seed{a.seed} frozen dependency repair 20261011'
  assert not Task.get_tasks(project_name=old.PROJECT,task_name='^'+re.escape(name)+'$')
  item=dict(status='creation_intent',name=name,parent_failed_task=parentid,recipe=recipe,recipe_sha256=publication['recipe_sha256'],fleet=snapshot)
  state['jobs'][key]=item;old.save(journal,state)
  task=Task.create(project_name=old.PROJECT,task_name=name,task_type=Task.TaskTypes.training,binary='python3.12',detect_repository=False,packages=False,add_task_init_call=False)
  item.update(task_id=task.id,status='created');old.save(journal,state)
  task.output_uri='http://10.100.34.118:8081';task.set_script(repository='',branch='',commit='',working_dir='.',entry_point=source.name,diff=source.read_text())
  task.set_packages(['clearml==2.1.2','numpy==1.26.4','scipy==1.14.1']);task.set_base_docker(old.IMAGE,docker_arguments=docker['arguments'])
  params={k.removeprefix('General/'):v for k,v in parent.get_parameters().items()}
  params.update(recipe=old.canonical(recipe),recipe_sha256=publication['recipe_sha256'],semantic_training_identity=recipe['semantic_training_identity'],consumer_sha256=old.sha(source))
  task.set_parameters(params);task.add_tags(['Recover-Before-Fuse','3090-frozen-dependency-repair-authorized-20261011','independent-checkpoint-acceptance-pending'])
  task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==recipe['consumer_sha256']
  actual=task.get_parameters();assert all(actual.get('General/'+k)==str(v) for k,v in params.items());assert task.data.to_dict()['container']==docker
  fleet(owned|{task.id});item['status']='enqueue_intent';old.save(journal,state)
  Task.enqueue(task,queue_id=old.QUEUE);task.reload();item['status']=str(task.status);old.save(journal,state)
  print(json.dumps(dict(seed=a.seed,task_id=task.id,status=str(task.status))),flush=True)
if __name__=='__main__':main()
