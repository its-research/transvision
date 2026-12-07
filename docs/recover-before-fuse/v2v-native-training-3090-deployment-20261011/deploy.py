"""Deploy three admitted native training recipes to one serial GPU8-3090 queue."""
import argparse,datetime,fcntl,hashlib,json,re
from pathlib import Path
from clearml import Task
from clearml.backend_api.session.client import APIClient
ROOT=Path(__file__).resolve().parent
INPUT=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-identity-target-only-v2-20261006T204325976623Z')
CONSUMER=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/v2v4real-native-v2-corrected-target-training-path-20261006T204945105209Z/tools/run_v2v4real_identity_gpu_native_v2.py')
SOURCE_SHA='651f37191fa81e133351e836060d02d0dbfe84c3bf48b702aecf2046aa102c6c'
PINS={1337:'7feee5b6ad4549b05864ddc284652e0790aa5698b5acde540d648dbab58a90e3',2027:'72e1fd7e70c65792e80315354516c3bdd498a5f54c844abbb4811d1ff23b085b',3407:'37d5edd3622d6685d311a3af13e1d1a0571a59d19f1d492eda5144da24475ce7'}
QUEUE='f599c282a8a848d1a0c8d47519a679c3';HOST='10.100.34.27';WORKER=HOST+'-3090:gpu0,1,2,3,4,5,6,7'
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
PROJECT='Thesis/Recover-Before-Fuse/Training'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def data(x):return x.to_dict() if hasattr(x,'to_dict') else x
def rows(r,key):
 v=r.response;return [data(x) for x in (v if isinstance(v,list) else getattr(v,key))]
def save(path,v):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(v,ensure_ascii=False,default=str,indent=2)+'\n');temp.replace(path)
api=APIClient()
def fleet(owned):
 now=datetime.datetime.now(datetime.timezone.utc);ws=rows(api.workers.get_all(last_seen=600),'workers');qs=rows(api.queues.get_all(),'queues');tasks=[]
 for page in range(10):
  part=rows(api.tasks.get_all(status=['in_progress','queued'],only_fields=['id','status','last_worker','execution.queue'],page=page,page_size=100),'tasks');tasks+=part
  if len(part)<100:break
 else:raise RuntimeError('Incomplete active task inventory')
 subscribers=[w for w in ws if any(q['id']==QUEUE for q in w.get('queues',[]))]
 assert len(subscribers)==1 and subscribers[0]['id']==WORKER,'Unexpected eight-card queue subscribers'
 for w in ws:
  if w.get('ip')!=HOST and not w['id'].startswith(HOST+':') and not w['id'].startswith(HOST+'-'):continue
  stamp=datetime.datetime.fromisoformat(str(w['last_activity_time']).replace('Z','+00:00'));assert 0<=(now-stamp).total_seconds()<90
  assert not w.get('task') or w['task']['id'] in owned,'3090 worker busy with another task'
 target_queues={q['id'] for q in qs if '3090' in q.get('name','')}
 for q in qs:
  if q['id'] in target_queues:
   for e in q.get('entries') or []:assert e['task'] in owned and q['id']==QUEUE,'Other overlapping queued task'
 by_worker={w['id']:w for w in ws}
 for t in tasks:
  if t['status']=='in_progress':
   assert t.get('last_worker') in by_worker,'Unresolved active worker binding'
   w=by_worker[t['last_worker']]
   if w.get('ip')==HOST:assert t['id'] in owned and w['id']==WORKER,'Task-derived 3090 conflict'
  q=(t.get('execution') or {}).get('queue');q=q.get('id') if isinstance(q,dict) else q
  if t['status']=='queued' and q in target_queues:assert t['id'] in owned and q==QUEUE
 return {'checked_at':now.isoformat(),'workers':[w for w in ws if w.get('ip')==HOST],'queues':[q for q in qs if q['id'] in target_queues],'active_tasks':tasks}

def prepare():
 assert sha(CONSUMER)==SOURCE_SHA
 jobs=[]
 for seed,pin in PINS.items():
  base=INPUT/f'seed{seed}/cloud-input-publication';ad=base/'independent-readback-receipt.json';assert sha(ad)==pin;proof=json.loads(ad.read_text())
  assert proof['kind']=='v2v4real_native_v2_training_input_registered_full_byte_and_member_readback_v1'
  assert proof['all_registered_artifacts_and_archive_members_independently_read_back'] is True
  assert proof['CUDA_branch_state_or_priority_source_included'] is False and proof['source_closure_module_count']==27
  for spec in proof['registered_artifacts'].values():
   owner=Task.get_task(task_id=spec['task']);asset=owner.artifacts[spec['key']]
   assert str(owner.status)=='completed' and asset.hash==spec['sha256'] and asset.size==spec['bytes']
  path=base/'bundle-plan.registered-bytes';assert sha(path)==proof['registered_artifacts']['bundle-plan']['sha256'];p=json.loads(path.read_text());semantic=p['semantic'];identity=hashlib.sha256(canonical(semantic).encode()).hexdigest()
  assert identity==proof['semantic_training_identity']==p['semantic_training_identity'] and semantic['seed']==seed
  assert p['kind']=='v2v4real_native_joint_identity_admitted_GPU_input_bundle_v2' and semantic['native_target_contract']=='author_native_mapped_id_one_explicit_association_v2'
  name=f'V2V native corrected-target joint identity seed{seed} '+identity[:16]
  assert not Task.get_tasks(project_name=PROJECT,task_name='^'+re.escape(name)+'$'),'Existing training must be preserved and reconciled'
  recipe=dict(seed=seed,world_size=8,input_bundle=proof['registered_artifacts']['input-bundle'],bundle_plan_sha256=sha(path),semantic_training_identity=identity,consumer_sha256=SOURCE_SHA,cloud_input_bytes_independently_read=True,disjoint_physical_worker_admitted=True,cloud_input_admission_sha256=pin,native_target_contract=semantic['native_target_contract'])
  jobs.append({'seed':seed,'name':name,'recipe':recipe,'recipe_sha256':hashlib.sha256(canonical(recipe).encode()).hexdigest(),'status':'qualified_not_created'})
 return jobs

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args()
 with (ROOT/'deployment.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);journal=ROOT/'submission.json';assert not journal.exists(),'Prior intent exists; reconcile outcome, never resubmit blindly'
  jobs=prepare();snapshot=fleet(set());save(ROOT/'preflight.json',{'jobs':jobs,'fleet':snapshot,'source_sha256':SOURCE_SHA,'queue':QUEUE,'world_size':8,'serial_seeds':[1337,2027,3407],'input_qualification_revalidated':True,'scientific_acceptance':False})
  if not args.execute:print('Three original recipes qualified; GPU8-3090 disjoint; dry run only');return
  state={'authority':'User 2026-10-11: 恢复3090GPU的使用; 部署后续相关任务','jobs':jobs,'queue':QUEUE,'scientific_acceptance':False};save(journal,state);owned=set()
  for job in jobs:
   assert not Task.get_tasks(project_name=PROJECT,task_name='^'+re.escape(job['name'])+'$')
   fleet(owned);job['status']='creation_intent';save(journal,state)
   t=Task.create(project_name=PROJECT,task_name=job['name'],task_type=Task.TaskTypes.training,binary='python3.12',detect_repository=False,packages=False,add_task_init_call=False)
   job.update(task_id=t.id,status='created');owned.add(t.id);save(journal,state)
   t.output_uri='http://10.100.34.118:8081';t.set_script(repository='',branch='',commit='',working_dir='.',entry_point='native_identity_v2.py',diff=CONSUMER.read_text());t.set_packages(['clearml==2.1.2','numpy==1.26.4','scipy==1.14.1'])
   t.set_base_docker(IMAGE,docker_arguments='--network host --shm-size 16g -e CLEARML_AGENT_FORCE_TASK_INIT=0 -e NCCL_P2P_DISABLE=1 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e NVIDIA_TF32_OVERRIDE=0 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1')
   params=dict(recipe=canonical(job['recipe']),recipe_sha256=job['recipe_sha256'],seed=job['seed'],world_size=8,semantic_training_identity=job['recipe']['semantic_training_identity'],consumer_sha256=SOURCE_SHA,checkpoint_qualified=False,GPU_model_restriction=True,allowed_multi_GPU_model='3090')
   t.set_parameters(params);t.add_tags(['Recover-Before-Fuse','V2V-native-target-v2','joint-cross-source-temporal','independent-checkpoint-admission-pending','3090-authorized-20261011'])
   t.reload();assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==SOURCE_SHA
   actual=t.get_parameters();assert all(actual.get('General/'+k)==str(v) for k,v in params.items())
   fleet(owned);job['status']='enqueue_intent';save(journal,state);Task.enqueue(t,queue_id=QUEUE);t.reload();job['status']=str(t.status);save(journal,state);print(json.dumps({'seed':job['seed'],'task_id':t.id,'status':str(t.status)}),flush=True)
if __name__=='__main__':main()
