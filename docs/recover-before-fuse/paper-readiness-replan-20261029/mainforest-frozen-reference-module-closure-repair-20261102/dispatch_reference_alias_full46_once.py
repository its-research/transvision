"""Single explicitly authorized full46 retry, only after both package SHA readbacks."""
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
import json,datetime,fcntl,subprocess,shlex
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026');I=C.parent;H=Path(__file__).absolute().parent;REC=H/'authorized-full46-reference-alias-retry-20261102.json';Q4='9350f33af13a448da8339eb7bea52fdf';Q8='b4848a934ecc4aa6b48a80e6fc8ec602';WORKER='10.100.34.18-A100:gpu4,5,6,7';TEACHER='832a23d19dec4ddab3aa07963e5f6b27'
def api(service,action,data):
 r=Session().send_request(service,action,json=data);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
def sha(p):
 # Only the two original bootstrap sources are streamed; no payload is stored on112.
 code="import sys,hashlib; h=hashlib.sha256(); stream=sys.stdin.buffer;\nfor block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)\nprint(h.hexdigest())"
 path=Path(p)
 before=path.stat()
 with path.open('rb') as stream:
  r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],stdin=stream,text=True,capture_output=True,timeout=90)
 assert r.returncode==0,r.stderr
 after=path.stat()
 assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 value=r.stdout.strip();assert len(value)==64 and all(c in '0123456789abcdef' for c in value)
 return value
def routing_on112(source,workers):
 # Compile/import and the original resource predicates run only on112.
 # The actual A100 source remains byte-identical to the approved bootstrap.
 code=r'''
import sys,json,hashlib,datetime
p=json.load(sys.stdin);source=p['source']
assert hashlib.sha256(source.encode()).hexdigest()=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
namespace={'__name__':'frozen_A100_resource_routing_only','__file__':'frozen-bootstrap-source-545dcf3b.py'}
exec(compile(source,'frozen-bootstrap-source-545dcf3b.py','exec'),namespace)
observed=namespace['validate_worker_ownership'](p['workers'],datetime.datetime.now(datetime.timezone.utc))
print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),allowed_workers=sorted(namespace['A100_GROUPS']),physical_UUIDs=namespace['A100_GROUPS'],worker_observations=observed,source_sha256='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768',original_predicate_executed=True,model_or_Task_started=False)))
'''
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(dict(source=source,workers=workers)),capture_output=True,text=True,timeout=90)
 assert r.returncode==0,r.stderr
 result=json.loads(r.stdout)
 assert result['source_sha256']=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768' and result['original_predicate_executed'] is True and result['model_or_Task_started'] is False
 return result
def preservation_receipts_on112(path):
 # The collector serializes the same receipt again. Bind both exact original
 # byte streams, then require every parsed field to agree, including all234
 # member records. Hashing and JSON evidence comparison run only on112.
 code=r'''
import sys,json,hashlib
from pathlib import Path
def pairs(rows):
 out={}
 for key,value in rows:
  assert key not in out,'duplicate receipt field'
  out[key]=value
 return out
def strict(raw):
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite receipt')))
raw=sys.stdin.buffer.read()
original=Path('/home/lbin/rbf-mainforest6291-full-failure-archive-stream-20261102/saved-archive-and-all-members-SHA.json')
before=original.stat();source=original.read_bytes();after=original.stat()
assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
saved_sha=hashlib.sha256(raw).hexdigest();source_sha=hashlib.sha256(source).hexdigest()
assert saved_sha=='16d328962ea7fd8a4f473ca34f003c331d727d7b266a2abe260fcca14dd45524','saved receipt byte identity differs'
assert source_sha=='a78985153208199de630fa7c97a8f52097bbe067ccbbe0e91cd85f4f37295a6c','original receipt byte identity differs'
saved,receipt=strict(raw),strict(source)
assert saved==receipt,'receipt fields differ'
assert receipt['saved_archive_bytes']==35727575040 and receipt['saved_archive_sha256']=='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
assert receipt['all_member_SHA_verified'] is True and len(receipt['members'])==len({r['name'] for r in receipt['members']})==234
print(json.dumps(dict(saved_receipt_SHA256=saved_sha,original_receipt_SHA256=source_sha,all_receipt_fields_and_234_members_exact=True,model_or_Task_started=False)))
'''
 path=Path(path);before=path.stat()
 with path.open('rb') as stream:
  r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],stdin=stream,capture_output=True,text=True,timeout=90)
 assert r.returncode==0,r.stderr
 after=path.stat()
 assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 result=json.loads(r.stdout)
 assert result['all_receipt_fields_and_234_members_exact'] is True and result['model_or_Task_started'] is False
 return result
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--explicit-split-storage-once-approved',action='store_true');parser.add_argument('--authorization',type=Path,required=True);args=parser.parse_args()
assert args.explicit_split_storage_once_approved,'Requires the separate human approval for this new full retry'
assert not __import__('sys').flags.optimize
grant=json.loads(args.authorization.read_bytes())
assert grant['approved'] is True and grant['scope']=='mainforest2027_reference_alias_dependency_first_full46_retry_once'
assert type(grant['maximum_attempts']) is int and grant['maximum_attempts']==1 and grant['automatic_retry'] is False
assert grant['previous_failed_task']=='6291e52825e245a08c9a113fd80d1707' and grant['bootstrap_SHA256']=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
assert grant['original_namespace_unchanged'] is True and grant['job_package_SHA256']=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f' and grant['semantic_tolerance']==[1e-8,1e-8] and grant['factor_tolerance']==[1e-4,1e-4] and grant['events']==7445 and grant['sequences']==46 and grant['factor_rows']==225177
assert grant['reuse6_fresh40'] is True and grant['preserve_live_tasks'] is True
assert grant['terminal_collection_approved'] is True and grant['collection_entry_SHA256']=='c4527852983c7481dd5ac596f1799777b75870df69eeeb7d507441d2fedab20c'
assert type(grant['collection_maximum_attempts']) is int and grant['collection_maximum_attempts']==1
assert grant['source_code_API']=='http://10.100.35.118:8008' and grant['artifact_files_host']=='http://10.100.34.118:8081'
assert Session.get_api_server_host().rstrip('/')=='http://10.100.35.118:8008'
previous=Task.get_task(task_id=grant['previous_failed_task']);previous.reload();assert str(previous.status)=='failed'
assert previous.data.script.diff==(C/'split-bootstrap-original-namespace-repair-20261102.py').read_text()
archive_root=Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-6291e528-full-failure-archive-readback-20261102')
proof_path=archive_root/'full-failure-archive-readback.json'
assert (archive_root/'attempt-preservation.tar').stat().st_size==35727575040
state=json.loads((archive_root/'state.json').read_bytes());assert state['stage']=='complete_source_and_saved_archive_all234_member_SHA_passed' and state['full_archive_SHA_verified'] is True
proof=json.loads(proof_path.read_bytes())
assert proof['source_task']==previous.id and proof['saved_archive_bytes']==35727575040 and proof['saved_archive_sha256']=='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
assert proof['all_member_SHA_verified'] is True and len(proof['members'])==len({r['name'] for r in proof['members']})==234
assert proof['source_HTTP_full_SHA_verified'] is True and proof['registered_index_sha256']=='6e673e34ce6286aefa17fb4d77f31acd3d85663bc4017b819362b4ffa5dd40ec'
assert proof['entry_SHA256']=='1f43b2484d7c3662e99711f8e70d9936de37a5aeb07b7e47b111f64af5b9997e' and proof['archive_payload_saved_on112'] is False and proof['Mac_computation'] is False and proof['scientific_acceptance'] is False
code="from pathlib import Path;import hashlib;print(hashlib.sha256(Path('/home/lbin/rbf-mainforest6291-full-failure-archive-stream-20261102/saved-archive-and-all-members-SHA.json').read_bytes()).hexdigest())"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
preservation_receipts=preservation_receipts_on112(proof_path)
assert preservation_receipts['original_receipt_SHA256']==r.stdout.strip()
a=previous.artifacts['attempt-preservation'];assert a.size==proof['saved_archive_bytes'] and a.hash==proof['saved_archive_sha256']


with (H/'authorized-reference-alias-full46-dispatch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not REC.exists(),'Inspect existing full46 attempt; never duplicate'
 prepared=json.loads((I/'concrete-publication-and-full-retry-plan-20261024.json').read_bytes());pub=json.loads((I/'authorized-two-package-publication.json').read_bytes());assert pub['status']=='completed' and pub['all_two_packages_full_SHA_readback_passed'] is True and len(pub['files'])==2
 publication=Task.get_task(task_id=pub['task_id']);publication.reload();assert str(publication.status)=='completed'
 for row in pub['files']:
  assert row['full_byte_SHA_readback_passed'] is True
  a=publication.artifacts[row['name']];assert a.size==row['bytes'] and a.hash==row['sha256']
 assert sha(I/'clearml_full46_bootstrap_candidate.py')==prepared['bootstrap_sha256']=='b8ef6f27ebfd8f1f0589ab6c816a665c284f28a1b3402978aa18d0e36e967be8'
 source=(H/'bootstrap_reference_alias_dependency_first.py').read_text();assert sha(H/'bootstrap_reference_alias_dependency_first.py')=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
 prepared=dict(prepared,bootstrap_sha256='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768',storage_workspace_parent='/clearml_agent_cache',root_minimum_free_bytes=474870010671,full_retry_requires_new_explicit_authorization=True)
 jobpub=json.loads((H/'authorized-alias-job-publication.json').read_bytes());assert jobpub['status']=='completed' and jobpub['all_job_package_full_SHA_readback_passed']
 jobtask=Task.get_task(task_id=jobpub['task_id']);jobtask.reload();assert str(jobtask.status)=='completed'
 asset=jobtask.artifacts['paired-runtime-job'];assert asset.size==1791462 and asset.hash=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
 prepared.update(job_publication_task=jobtask.id,job_unpacked_bytes=16978236,minimum_pre_input_free_bytes_candidate=112335939274)
 teacher=Task.get_task(task_id=TEACHER);teacher.reload();assert str(teacher.status) in ('completed','in_progress') and teacher.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
 workers=api('workers','get_all',{})['workers'];routing=routing_on112(source,workers)
 prepared.update(worker='actual_claimant_from_allowed_workers',allowed_workers=routing['allowed_workers'],admitted_A100_physical_UUIDs=routing['physical_UUIDs'],legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding')
 for queue in (Q4,Q8):assert not api('queues','get_by_id',{'queue':queue})['queue'].get('entries')
 plan=dict(prepared,publication_task=publication.id,publication_and_once_full_retry_authorized=True)
 state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',task_id=None,authority='Requires separate human approval: dependency-first original reference alias repair; full failed6291 archive preservation; same original46/7445/225177 scope, reuse6 fresh40, original tolerances and no task mutation',publication_task=publication.id,worker='actual_claimant_from_allowed_workers',allowed_workers=routing['allowed_workers'],remote_worker_source_check=routing,queue=Q4,bootstrap_sha256=prepared['bootstrap_sha256'],plan=plan,full_runtime_resource_admitted=False,full_forest_accepted=False,teacher_modified=False,automatic_retry=False)
 def save():REC.write_text(json.dumps(state,indent=2)+'\n')
 save()
 try:
  parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload();assert str(parent.status)=='completed'
  task=Task.clone(source_task=parent,name='forest2027 full46 reference alias dependency-first reuse6 fresh40 once 20261102');state['task_id']=task.id;save()
  script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='full46_bootstrap.py',diff=source);api('tasks','edit',{'task':task.id,'script':script})
  task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True)});task.output_uri='http://10.100.34.118:8081';task.set_tags(['forest2027','full46-semantic-audit','reuse6-fresh40','paired-independent-fresh','four-A100','one-shot-authorized','no-teacher-mutation']);task.reload()
  assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container'];assert json.loads(task.get_parameters()['General/plan'])==plan
  state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=Q4);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps({k:v for k,v in state.items() if k!='plan'}),flush=True)
 except BaseException as exc:
  state.update(stage='submission_error_inspect_same_attempt',error=repr(exc));save();raise
