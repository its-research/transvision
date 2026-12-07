from pathlib import Path
import hashlib,json,datetime,fcntl
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent;RECORD=P/'numeric-submission.json';QUEUE='9350f33af13a448da8339eb7bea52fdf'
def api(s,a,d):
 r=Session().send_request(s,a,json=d);r.raise_for_status();v=r.json();assert v['meta']['result_code']==200;return v['data']
def main():
 with (P/'dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not RECORD.exists(),'Do not repeat existing attempt'
  publication=json.loads((P/'publication.json').read_bytes());assert publication['stage']=='full_SHA_readback_passed' and publication['explicit_publication_authorized'] is True
  assert publication['sha256']=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
  source=(P/'a100_numeric_bootstrap.py').read_text();source_sha=hashlib.sha256(source.encode()).hexdigest();assert source_sha==json.loads((P/'bootstrap-preparation.json').read_bytes())['source_sha256']==json.loads((P/'download-helper-controls.json').read_bytes())['bootstrap_sha256']
  now=datetime.datetime.now(datetime.timezone.utc);workers=[]
  for w in api('workers','get_all',{})['workers']:
   if not w['id'].startswith('10.100.34.18-A100:gpu'):continue
   assert 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<120
   t=w.get('task');t=t.get('id') if isinstance(t,dict) else t;workers.append({'id':w['id'],'task':t})
  assert any(w['id'].endswith(':gpu0,1,2,3,4,5,6,7') and not w['task'] for w in workers)
  assert any(w['id'] in ('10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7') and not w['task'] for w in workers)
  for q in [QUEUE,'b4848a934ecc4aa6b48a80e6fc8ec602']:assert not api('queues','get_by_id',{'queue':q})['queue'].get('entries')
  parent=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');assert str(parent.status)=='completed'
  state={'at':now.isoformat(),'stage':'create_requested','source_sha256':source_sha,'input_package_sha256':publication['sha256'],'workers_before_submission':workers,'automatic_retry':False,'scope':'46 sequences, 7445 events, 223355 teacher factor rows; original independent CPU oracles; semantic 1e-8 factor 1e-4; 4 parallel sequences','task_id':None}
  def save():RECORD.write_text(json.dumps(state,indent=2)+'\n')
  with RECORD.open('x') as f:json.dump(state,f)
  task=Task.clone(source_task=parent,name='teacher3407 full46 independent numeric A100 four CPU lanes 20261026');state['task_id']=task.id;save()
  script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='a100_numeric_bootstrap.py',diff=source);api('tasks','edit',{'task':task.id,'script':script});task.set_parameters({'General/input_url':publication['url'],'General/input_sha256':publication['sha256']});task.output_uri='http://10.100.34.118:8081';task.set_tags(['teacher3407','full46-independent-numeric','CPU-four-lanes','no-numeric-tolerance-change','no-automatic-retry']);task.reload();assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container']
  state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps(state))
if __name__=='__main__':main()
