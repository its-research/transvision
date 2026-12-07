"""Submit the authorized replacement only after complete preservation and stop.

Never retry an existing submission or modify any worker, queue, scorer or caps.
"""
import datetime,hashlib,json
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
OLD='2642a57055da45d19d817b131d84fac1'
WORKER='10.100.34.18-A100:gpu0,1,2,3'
QUEUE='9350f33af13a448da8339eb7bea52fdf'
NAME='teacher3407 four-A100 combined storage prefix-qualified replacement 20261021'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as stream:
  for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
 return h.hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
def main():
 path=P/'replacement-submission.json';assert not path.exists(),'existing submission: inspect, never duplicate'
 proof=json.loads((P/'remote-preservation-stopgate.json').read_text())
 assert proof['old_task']==OLD and proof['full_remote_archive_and_member_readback_by_preservation_task']
 for row in proof['completed_sequences']:
  file=Path(row['path']);assert file.is_file() and file.stat().st_size==row['bytes'] and sha(file)==row['sha256']
 old=Task.get_task(task_id=OLD);assert str(old.status)=='stopped'
 helper=Task.get_task(task_id=proof['preservation_task']);assert str(helper.status)=='completed'
 assert hashlib.sha256(helper.data.script.diff.encode()).hexdigest()==proof['preservation_source_sha256']
 assert sha(Path(proof['receipt_path']))==proof['receipt_sha256']
 from stop_after_remote_preservation import verify_receipt
 registry={k:{'bytes':a.size,'sha256':a.hash} for k,a in helper.artifacts.items()}
 receipt=json.loads(Path(proof['receipt_path']).read_text())
 assert verify_receipt(receipt,registry,'da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b')==proof['archives']
 assert hashlib.sha256(old.data.script.diff.encode()).hexdigest()=='da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b'
 old_plan=json.loads(old.get_parameters()['General/plan'])
 plan=json.loads((P/'replacement-plan-candidate.json').read_text())
 assert set(plan)-set(old_plan)=={'combined_storage_gate'} and not set(old_plan)-set(plan)
 for key in old_plan:
  if key!='bootstrap_sha256':assert old_plan[key]==plan[key],key
 source=(P/'teacher3407_combined_storage_candidate.py').read_text();assert hashlib.sha256(source.encode()).hexdigest()==plan['bootstrap_sha256']
 bundle=P/'comparison-with-independent-targets.tar.gz';gate=plan['combined_storage_gate']
 assert bundle.stat().st_size==gate['bundle_bytes'] and sha(bundle)==gate['bundle_sha256']
 session=Session()
 def api(service,action,payload):
  r=session.send_request(service,action,json=payload);r.raise_for_status();d=r.json();assert d['meta']['result_code']==200,d['meta'];return d['data']
 def capacity():
  workers=api('workers','get_all',{})['workers'];now=datetime.datetime.now(datetime.timezone.utc);observed=[];eligible=[]
  for w in workers:
   if not w['id'].startswith('10.100.34.18-A100:gpu'):continue
   cards=set(map(int,w['id'].split(':gpu')[1].split(',')))
   age=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()
   if cards & {0,1,2,3}:
    assert not w.get('task'),'GPU intersection occupied';assert 0<=age<90,'stale worker'
    observed.append({'worker':w['id'],'age_seconds':age})
   if any(q['id']==QUEUE for q in w.get('queues',[])) and not w.get('task'):
    assert 0<=age<90;eligible.append(w['id'])
  assert eligible==[WORKER],'shared queue is not uniquely routed to GPU0-3; do not change workers'
  q=api('queues','get_by_id',{'queue':QUEUE})['queue'];assert not q.get('entries'),'queue not empty'
  return {'checked_at':now.isoformat(),'overlapping_idle_workers':observed,'unique_eligible_worker':WORKER,'runtime_GPU_UUID_process_and_capacity_recheck_required':True}
 admission=capacity()
 assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='^'+NAME+'$')
 task=Task.clone(old,name=NAME)
 state={'task_id':task.id,'status':'created','old_task':OLD,'old_status':'stopped','preservation':proof['preservation_task'],'preservation_report_sha256':sha(P/'remote-preservation-stopgate.json'),'plan':plan,'capacity':admission,'expected_worker':WORKER,'full46_teacher_accepted':False}
 def save():path.write_text(json.dumps(state,indent=2)+'\n')
 save()
 assert not any(k.startswith('replay-rank') for k in task.artifacts),'new task unexpectedly inherited old output artifacts'
 script=old.data.script.to_dict();script.update(repository='',entry_point='teacher3407_combined_storage_candidate.py',working_dir='.',diff=source)
 api('tasks','edit',{'task':task.id,'script':script})
 task.set_parameters({'General/plan':canonical(plan),'General/recipe_sha256':hashlib.sha256(canonical(plan).encode()).hexdigest()})
 task.set_tags(['4xA100','teacher3407','combined-storage-optimization','paired-independent-gate-before-full46','user-authorized-replacement'])
 task.upload_artifact('combined-storage-gate-inputs',artifact_object=bundle,wait_on_upload=True)
 task.reload();a=task.artifacts['combined-storage-gate-inputs'];assert a.hash==gate['bundle_sha256'] and a.size==gate['bundle_bytes']
 with requests.get(a.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as r:
  r.raise_for_status();r.raw.decode_content=False;data=r.raw.read()
 assert len(data)==gate['bundle_bytes'] and hashlib.sha256(data).hexdigest()==gate['bundle_sha256']
 assert task.data.script.diff==source and task.data.to_dict()['container']==old.data.to_dict()['container']
 assert task.get_parameters()['General/plan']==canonical(plan)
 state.update(capacity=capacity(),status='enqueue_requested',source_and_input_readback=True);save()
 Task.enqueue(task,queue_id=QUEUE)
 task.reload();state.update(status=str(task.status),enqueued_at=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
 print(json.dumps({'task_id':task.id,'status':str(task.status),'expected_worker':WORKER,'paired_gate_execution_pending':True}))
if __name__=='__main__':main()
