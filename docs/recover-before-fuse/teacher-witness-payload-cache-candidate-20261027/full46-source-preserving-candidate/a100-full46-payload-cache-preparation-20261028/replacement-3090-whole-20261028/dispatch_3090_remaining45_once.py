"""Prepare once, then enqueue the same task only after the authorized predecessor stop."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,time
P=Path(__file__).resolve().parent;B=P.parent;D=B.parents[2]
QUEUE='f599c282a8a848d1a0c8d47519a679c3';Q4='a42b106a00ce4ac09a42454df7541e89'
WORKER='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7';OLD='cf529ba944c04448bb371e1b45a98a7c'
BOOT='5d5d7a0805dcaddd8dbb78107fb4d980bcc1fc606fdc3bcbc59555b0444d4da2'
OVERLAY='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
MANIFEST='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
PILOT='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def snapshot(api):
 rows=api('workers','get_all',{'last_seen':120})['workers'];now=datetime.datetime.now(datetime.timezone.utc);seen=[]
 for w in rows:
  if not w['id'].startswith('10.100.34.27-3090:gpu'):continue
  owner=w.get('task');owner=owner.get('id') if isinstance(owner,dict) else owner
  assert not owner,'Whole3090 host occupied; preserve all tasks'
  assert 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<120
  seen.append(w['id'])
 assert set(seen)=={WORKER,'10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7'}
 for q in (QUEUE,Q4):assert not api('queues','get_by_id',{'queue':q})['queue'].get('entries')
 return {'at':now.isoformat(),'idle_workers':seen}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','enqueue']);a=ap.parse_args();assert not __import__('sys').flags.optimize
 from clearml import Task
 from clearml.backend_api.session import Session
 s=Session()
 def api(service,action,data):
  r=s.send_request(service,action,json=data);r.raise_for_status();b=r.json();assert b['meta']['result_code']==200;return b['data']
 assert sha(P/'teacher3090_remaining45_bootstrap.py')==BOOT
 proof=D/'3090-whole-and-5090-rear-admission-20261028/3090-resource-proof.json';pr=json.loads(proof.read_bytes())
 assert pr['full_SHA_readback'] and pr['sha256']=='b141b4a6414f86d3232b479bb6ff91a2a1f45523e40dba342a0f98831b498fbe'
 assert sha(pr['path'])==pr['sha256'];inventory=json.loads(Path(pr['path']).read_bytes());assert inventory['all_requested_checks_passed']
 probe=Task.get_task(task_id=pr['task']);assert str(probe.status)=='completed' and probe.artifacts['resource-inventory'].hash==pr['sha256']
 assert json.loads(Path('/Volumes/Data/test/recover-before-fuse/teacher3407-repair-switch-20261028/3090-source-collector-preflight/preflight.json').read_bytes())['source_preflight_passed']
 overlay=json.loads((B/'overlay-publication.json').read_bytes());base=json.loads((D/'teacher-a100-numeric-migration-20261026/publication.json').read_bytes())
 assert overlay['stage']==base['stage']=='full_SHA_readback_passed' and overlay['sha256']==OVERLAY
 assert base['sha256']=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
 assert overlay['all9_members_SHA_equal'] and sha(overlay['readback_path'])==OVERLAY
 record=B/'remaining45-submission.json'
 with (B/'remaining45-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def save():record.write_text(json.dumps(state,indent=2)+'\n')
  first=snapshot(api);time.sleep(2);second=snapshot(api)
  if a.phase=='prepare':
   assert not record.exists(),'No duplicate/retry'
   parent=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');assert str(parent.status)=='completed'
   state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'create_requested','task_id':None,'source_sha256':BOOT,'overlay_sha256':OVERLAY,'manifest_sha256':MANIFEST,'reuse0087_original_report_SHA':PILOT,'worker':WORKER,'queue':QUEUE,'predecessor':OLD,'authority':'User authorized repaired teacher stop/replacement, then use3090 whole host; original once remaining45 grant unused','resource_snapshots':[first,second],'resource_proof':str(proof),'automatic_retry':False,'old_teacher_modified':False,'parallel_sequences':4,'CUDA_disabled':True}
   with record.open('x') as f:json.dump(state,f,indent=2)
   task=Task.clone(source_task=parent,name='teacher3407 repaired observable payload-cache remaining45 on3090 whole host')
   state.update(task_id=task.id,stage='created');save()
   source=(P/'teacher3090_remaining45_bootstrap.py').read_text();script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='teacher3090_remaining45_bootstrap.py',diff=source)
   api('tasks','edit',{'task':task.id,'script':script})
   task.set_parameters({'General/input_url':base['url'],'General/input_sha256':base['sha256'],'General/candidate_overlay_url':overlay['url'],'General/candidate_overlay_sha256':OVERLAY})
   task.output_uri='http://10.100.34.118:8081';task.set_tags(['teacher3407','independent-targets','remaining45','reuse0087','3090-whole-host','CPU-four-lanes','no-automatic-retry']);task.reload()
   assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container']
   state.update(stage='prepared_created_not_enqueued',status=str(task.status));save()
  else:
   state=json.loads(record.read_bytes());assert state['stage']=='prepared_created_not_enqueued' and state['source_sha256']==BOOT and state['worker']==WORKER
   old=Task.get_task(task_id=OLD);assert str(old.status) in ('stopped','completed')
   preservation=P/'old-predecessor-stop-and-preservation.json';assert preservation.is_file();pres=json.loads(preservation.read_bytes());assert pres['task_id']==OLD and pres['registered_evidence_preserved'] and pres['stop_requested_under_direct_user_authority']
   task=Task.get_task(task_id=state['task_id']);assert str(task.status)=='created' and hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOT
   snapshot(api);state.update(stage='enqueue_requested',predecessor_status=str(old.status),old_stop_preservation_SHA=sha(preservation));save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',status=str(task.status));save()
  print(json.dumps({k:v for k,v in state.items() if k not in ['resource_snapshots']}),flush=True)
if __name__=='__main__':main()
