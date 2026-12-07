"""Single explicitly authorized full46 retry, only after both package SHA readbacks."""
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
import json,datetime,fcntl,subprocess,shlex
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026');I=C.parent;REC=C/'authorized-full46-submission.json';Q4='9350f33af13a448da8339eb7bea52fdf';Q8='b4848a934ecc4aa6b48a80e6fc8ec602';WORKER='10.100.34.18-A100:gpu4,5,6,7';TEACHER='832a23d19dec4ddab3aa07963e5f6b27'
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
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--explicit-split-storage-once-approved',action='store_true');args=parser.parse_args()
assert args.explicit_split_storage_once_approved,'Requires the separate human approval for this new full retry'
assert not __import__('sys').flags.optimize
with (C/'authorized-full46-dispatch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not REC.exists(),'Inspect existing full46 attempt; never duplicate'
 prepared=json.loads((I/'concrete-publication-and-full-retry-plan-20261024.json').read_bytes());pub=json.loads((I/'authorized-two-package-publication.json').read_bytes());assert pub['status']=='completed' and pub['all_two_packages_full_SHA_readback_passed'] is True and len(pub['files'])==2
 publication=Task.get_task(task_id=pub['task_id']);publication.reload();assert str(publication.status)=='completed'
 for row in pub['files']:
  assert row['full_byte_SHA_readback_passed'] is True
  a=publication.artifacts[row['name']];assert a.size==row['bytes'] and a.hash==row['sha256']
 assert sha(I/'clearml_full46_bootstrap_candidate.py')==prepared['bootstrap_sha256']=='b8ef6f27ebfd8f1f0589ab6c816a665c284f28a1b3402978aa18d0e36e967be8'
 source=(C/'split-bootstrap-either-four-20261029.py').read_text();assert sha(C/'split-bootstrap-either-four-20261029.py')=='971c5f8069c5def1a323fb248aedda476584a019c7b2902c219baa86f5e76884'
 prepared=dict(prepared,bootstrap_sha256='971c5f8069c5def1a323fb248aedda476584a019c7b2902c219baa86f5e76884',storage_workspace_parent='/clearml_agent_cache',root_minimum_free_bytes=474870010671,full_retry_requires_new_explicit_authorization=True)
 jobpub=json.loads((C/'authorized-job-publication.json').read_bytes());assert jobpub['status']=='completed' and jobpub['all_job_package_full_SHA_readback_passed']
 jobtask=Task.get_task(task_id=jobpub['task_id']);jobtask.reload();assert str(jobtask.status)=='completed'
 asset=jobtask.artifacts['paired-runtime-job'];assert asset.size==1791255 and asset.hash=='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'
 prepared.update(job_publication_task=jobtask.id,job_unpacked_bytes=16968500,minimum_pre_input_free_bytes_candidate=112335929331)
 teacher=Task.get_task(task_id=TEACHER);teacher.reload();assert str(teacher.status) in ('completed','in_progress') and teacher.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
 import importlib.util
 spec=importlib.util.spec_from_file_location('a100_routing_candidate',C/'split-bootstrap-either-four-20261029.py');routing=importlib.util.module_from_spec(spec);spec.loader.exec_module(routing)
 workers=api('workers','get_all',{})['workers'];routing.validate_worker_ownership(workers,datetime.datetime.now(datetime.timezone.utc))
 prepared.update(worker='actual_claimant_from_allowed_workers',allowed_workers=sorted(routing.A100_GROUPS),admitted_A100_physical_UUIDs=routing.A100_GROUPS,legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding')
 for queue in (Q4,Q8):assert not api('queues','get_by_id',{'queue':queue})['queue'].get('entries')
 plan=dict(prepared,publication_task=publication.id,publication_and_once_full_retry_authorized=True)
 state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',task_id=None,authority='Human approved this separate large-mount full46 once retry after live runtime admission; reuse original six sequences, independently recompute remaining40; preserve teacher, original packages and tolerances',publication_task=publication.id,worker='actual_claimant_from_allowed_workers',allowed_workers=sorted(routing.A100_GROUPS),queue=Q4,bootstrap_sha256=prepared['bootstrap_sha256'],plan=plan,full_runtime_resource_admitted=False,full_forest_accepted=False,teacher_modified=False,automatic_retry=False)
 def save():REC.write_text(json.dumps(state,indent=2)+'\n')
 save()
 try:
  parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload();assert str(parent.status)=='completed'
  task=Task.clone(source_task=parent,name='forest2027 full46 split-storage reuse6 fresh40 authorized once 20261026');state['task_id']=task.id;save()
  script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='full46_bootstrap.py',diff=source);api('tasks','edit',{'task':task.id,'script':script})
  task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True)});task.output_uri='http://10.100.34.118:8081';task.set_tags(['forest2027','full46-semantic-audit','reuse6-fresh40','paired-independent-fresh','four-A100','one-shot-authorized','no-teacher-mutation']);task.reload()
  assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container'];assert json.loads(task.get_parameters()['General/plan'])==plan
  state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=Q4);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps({k:v for k,v in state.items() if k!='plan'}),flush=True)
 except BaseException as exc:
  state.update(stage='submission_error_inspect_same_attempt',error=repr(exc));save();raise
