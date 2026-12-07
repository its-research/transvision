"""SDK-only orchestration for explicitly authorized independent Linux collection."""
from pathlib import Path
import json,datetime,fcntl,argparse,subprocess,shlex
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
REC=H/'authorized-independent-terminal-collection-once-20261102.json'
BOOTSTRAP='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
ENTRY='c4527852983c7481dd5ac596f1799777b75870df69eeeb7d507441d2fedab20c'
JOB_SHA='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
API='http://10.100.35.118:8008';FILES='http://10.100.34.118:8081'
Q4='9350f33af13a448da8339eb7bea52fdf';Q8='b4848a934ecc4aa6b48a80e6fc8ec602'
def authority(g):
 assert g['approved'] is True and g['scope']=='mainforest2027_reference_alias_dependency_first_full46_retry_once'
 assert g['previous_failed_task']=='6291e52825e245a08c9a113fd80d1707' and g['bootstrap_SHA256']==BOOTSTRAP and g['job_package_SHA256']==JOB_SHA
 assert g['terminal_collection_approved'] is True and g['collection_entry_SHA256']==ENTRY
 assert type(g['collection_maximum_attempts']) is int and g['collection_maximum_attempts']==1 and g['automatic_retry'] is False
 assert g['source_code_API']==API and g['artifact_files_host']==FILES
 assert g['sequences']==46 and g['events']==7445 and g['factor_rows']==225177 and g['reuse6_fresh40'] is True
 assert g['semantic_tolerance']==[1e-8,1e-8] and g['factor_tolerance']==[1e-4,1e-4]
 assert g['preserve_live_tasks'] is True
def sha_remote(path):
 before=path.stat();code="import sys,hashlib;h=hashlib.sha256();\nfor b in iter(lambda:sys.stdin.buffer.read(4*1024**2),b''):h.update(b)\nprint(h.hexdigest())"
 with path.open('rb') as f:r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],stdin=f,capture_output=True,text=True)
 assert r.returncode==0,'112 source SHA verification failed'
 after=path.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 return r.stdout.strip()
def api(service,action,payload):
 r=Session().send_request(service,action,json=payload);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
def routing_on112(source,workers):
 code=r'''
import sys,json,hashlib,datetime
p=json.load(sys.stdin);source=p['source']
assert hashlib.sha256(source.encode()).hexdigest()=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
namespace={'__name__':'frozen_A100_collection_routing_only','__file__':'frozen-bootstrap-source-545dcf3b.py'}
exec(compile(source,'frozen-bootstrap-source-545dcf3b.py','exec'),namespace)
observed=namespace['validate_worker_ownership'](p['workers'],datetime.datetime.now(datetime.timezone.utc))
print(json.dumps(dict(worker_observations=observed,source_sha256='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768',original_predicate_executed=True,model_or_Task_started=False)))
'''
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(dict(source=source,workers=workers)),capture_output=True,text=True,timeout=90)
 assert r.returncode==0,r.stderr
 result=json.loads(r.stdout)
 assert result['source_sha256']==BOOTSTRAP and result['original_predicate_executed'] is True and result['model_or_Task_started'] is False
 return result['worker_observations']
def main():
 p=argparse.ArgumentParser();p.add_argument('--authorization',type=Path,required=True);a=p.parse_args();g=json.loads(a.authorization.read_bytes());authority(g)
 assert Session.get_api_server_host().rstrip('/')==API,'Unexpected Task-source publication API'
 subpath=H/'authorized-full46-reference-alias-retry-20261102.json'
 if not subpath.exists():print(json.dumps(dict(stage='awaiting_original_new_attempt_submission',Task_created=False)));return
 sub=json.loads(subpath.read_bytes());source=Task.get_task(task_id=sub['task_id']);source.reload()
 assert sub['bootstrap_sha256']==BOOTSTRAP and json.loads(source.get_parameters()['General/plan'])==sub['plan'] and source.data.script.diff==(H/'bootstrap_reference_alias_dependency_first.py').read_text()
 if str(source.status) not in ('completed','failed','stopped'):
  print(json.dumps(dict(stage='waiting_for_same_producer_terminal',source_task=source.id,status=str(source.status),Task_created=False)));return
 assert sha_remote(H/'collection_task_entry.py')==ENTRY and sha_remote(H/'bootstrap_reference_alias_dependency_first.py')==BOOTSTRAP
 observed=routing_on112((H/'bootstrap_reference_alias_dependency_first.py').read_text(),api('workers','get_all',{})['workers'])
 for queue in (Q4,Q8):assert not api('queues','get_by_id',{'queue':queue})['queue'].get('entries')
 with (H/'independent-terminal-collection.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not REC.exists(),'Existing attempt: inspect it; do not duplicate'
  parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload();assert str(parent.status)=='completed' and parent.data.to_dict()['container']==source.data.to_dict()['container']
  plan=dict(approved=True,scope='mainforest2027_reference_alias_independent_terminal_collection_once',entry_sha256=ENTRY,maximum_attempts=1,automatic_retry=False,source_task=source.id,source_submission=sub,bootstrap_sha256=BOOTSTRAP,job_sha256=JOB_SHA,sequences=46,events=7445,factor_rows=225177,semantic_tolerance=[1e-8,1e-8],factor_tolerance=[1e-4,1e-4],preserve_existing_tasks=True,source_deletion_allowed=False,Mac_computation_allowed=False)
  state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',task_id=None,source_task=source.id,entry_SHA256=ENTRY,source_code_API=API,artifact_files_host=FILES,observed_A100_workers=observed,actual_runtime_resource_admitted=False,automatic_retry=False,full46_accepted=False)
  def save():q=REC.with_name(REC.name+'.tmp');q.write_text(json.dumps(state,indent=2)+'\n');q.replace(REC)
  save()
  try:
   task=Task.clone(source_task=parent,name='forest2027 independent terminal full46 collection once 20261102');state['task_id']=task.id;save()
   source_code=(H/'collection_task_entry.py').read_text();script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='independent_terminal_collection.py',diff=source_code)
   api('tasks','edit',dict(task=task.id,script=script));task.set_parameters({'General/collection':json.dumps(plan,sort_keys=True)});task.output_uri=FILES
   task.set_tags(['forest2027','independent-terminal-collection','four-A100','one-shot-authorized','no-GPU-model-math','no-teacher-mutation']);task.reload()
   assert task.data.script.diff==source_code and task.data.to_dict()['container']==parent.data.to_dict()['container'] and json.loads(task.get_parameters()['General/collection'])==plan
   state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=Q4);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps(state))
  except BaseException as exc:state.update(stage='submission_error_inspect_same_attempt',error_type=type(exc).__name__);save();raise
if __name__=='__main__':main()
