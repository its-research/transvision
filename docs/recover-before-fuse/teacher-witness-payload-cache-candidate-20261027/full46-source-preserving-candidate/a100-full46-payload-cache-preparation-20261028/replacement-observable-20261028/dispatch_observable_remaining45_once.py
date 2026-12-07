"""One explicitly authorized first candidate attempt on a genuinely free A100 group.

This dispatcher never stops, restarts, suspends or edits existing tasks.
"""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,time
HERE=Path(__file__).resolve().parent.parent
OBSERVED=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'teacher-a100-numeric-migration-20261026'
QUEUE='9350f33af13a448da8339eb7bea52fdf'
QUEUE8='b4848a934ecc4aa6b48a80e6fc8ec602'
BOOTSTRAP='00fbb3e282d8480b2b7cd99cbe97d8e00c260b0490093e262822857551e22707'
OVERLAY='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
MANIFEST='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
PILOT='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def resource_snapshot(api):
 observed=api('workers','get_all',{})['workers']
 now=datetime.datetime.now(datetime.timezone.utc);workers=[]
 for w in observed:
  if not w['id'].startswith('10.100.34.18-A100:gpu'):continue
  stamp=datetime.datetime.fromisoformat(w['last_activity_time'])
  assert 0<=(now-stamp).total_seconds()<120
  task=w.get('task');task=task.get('id') if isinstance(task,dict) else task
  suffix=w['id'].split(':gpu',1)[1];devices=set(int(x) for x in suffix.split(','))
  workers.append(dict(id=w['id'],task=task,devices=sorted(devices)))
 occupied=set()
 for w in workers:
  if w['task']:occupied.update(w['devices'])
 free=[w for w in workers if len(w['devices'])==4 and not w['task'] and not (set(w['devices']) & occupied)]
 assert free,'No physically non-overlapping free A100 four-card worker; keep existing tasks'
 assert any(len(w['devices'])==8 and not w['task'] for w in workers),'Eight-card worker overlaps four-card groups'
 for q in [QUEUE,QUEUE8]:assert not api('queues','get_by_id',{'queue':q})['queue'].get('entries')
 return dict(at=now.isoformat(),workers=workers,free_worker_candidates=free,occupied_physical_devices=sorted(occupied))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);a=ap.parse_args()
 assert sha(a.authorization)==a.authorization_sha256;auth=json.loads(a.authorization.read_bytes())
 assert auth['approved'] and auth['direct_human_reply_received'] and auth['execution_count']==1
 assert auth['scope']=='teacher3407_remaining45_A100_candidate_first_attempt_once'
 assert auth['bootstrap_sha256']==BOOTSTRAP and auth['overlay_sha256']==OVERLAY
 assert auth['preserve_existing_tasks'] is True
 assert json.loads((OBSERVED/'observability-and-source-controls.json').read_bytes())['all_checks_passed']
 assert auth['replaces_only_task_id']=='cf529ba944c04448bb371e1b45a98a7c'
 assert sha(OBSERVED/'a100_payload_cache_remaining45_bootstrap_observable.py')==BOOTSTRAP
 assert json.loads((HERE/'collector-contract-software-controls.json').read_bytes())['all_checks_passed']
 assert json.loads((HERE/'collector-three-family-preflight-20261028/preflight.json').read_bytes())['source_preflight_passed']
 overlay=json.loads((HERE/'overlay-publication.json').read_bytes());base=json.loads((OLD/'publication.json').read_bytes())
 assert overlay['stage']==base['stage']=='full_SHA_readback_passed' and overlay['sha256']==OVERLAY
 assert base['sha256']=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
 assert overlay['all9_members_SHA_equal'] is True and sha(Path(overlay['readback_path']))==OVERLAY
 from clearml import Task
 from clearml.backend_api.session import Session
 session=Session()
 def api(service,action,payload):
  r=session.send_request(service,action,json=payload);r.raise_for_status();v=r.json();assert v['meta']['result_code']==200;return v['data']
 record=HERE/'remaining45-submission.json'
 with (HERE/'remaining45-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not record.exists(),'Inspect the same attempt; do not create a duplicate'
  predecessor=Task.get_task(task_id=auth['replaces_only_task_id']);predecessor.reload()
  assert str(predecessor.status) in ('stopped','completed'),'Predecessor must be preserved and stopped before replacement'
  first=resource_snapshot(api);time.sleep(2);second=resource_snapshot(api)
  assert {w['id'] for w in first['free_worker_candidates']} & {w['id'] for w in second['free_worker_candidates']}
  parent=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');parent.reload();assert str(parent.status)=='completed'
  state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',task_id=None,source_sha256=BOOTSTRAP,
   overlay_sha256=OVERLAY,manifest_sha256=MANIFEST,reuse0087_original_report_SHA=PILOT,authorization_sha256=a.authorization_sha256,
   resource_snapshots=[first,second],automatic_retry=False,existing_tasks_modified=False)
  def save():record.write_text(json.dumps(state,indent=2)+'\n')
  with record.open('x') as f:json.dump(state,f,indent=2)
  task=Task.clone(source_task=parent,name='teacher3407 independent payload-cache remaining45 plus qualified0087')
  state['task_id']=task.id;save();source=(OBSERVED/'a100_payload_cache_remaining45_bootstrap_observable.py').read_text()
  script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='a100_payload_cache_remaining45_bootstrap_observable.py',diff=source)
  api('tasks','edit',{'task':task.id,'script':script})
  task.set_parameters({'General/input_url':base['url'],'General/input_sha256':base['sha256'],
   'General/candidate_overlay_url':overlay['url'],'General/candidate_overlay_sha256':OVERLAY})
  task.output_uri='http://10.100.34.118:8081';task.set_tags(['teacher3407','independent-targets','remaining45','original0087-reused','CPU-four-lanes','no-automatic-retry'])
  task.reload();assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container']
  resource_snapshot(api)
  state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=QUEUE);task.reload()
  state.update(stage='submitted',status=str(task.status));save();print(json.dumps(state))

if __name__=='__main__':main()
