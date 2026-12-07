"""Undeployed ClearML original full46 audit candidate; no submission or retry here.
Registered package publication, exact environment/resource admission and one-shot
full-retry authorization remain required before this may be enqueued externally.
"""
from pathlib import Path,PurePosixPath
import datetime,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile,traceback,uuid
HOST='http://10.100.34.118:8081'
TEACHER='832a23d19dec4ddab3aa07963e5f6b27'
RESERVATION_TASK='cf529ba944c04448bb371e1b45a98a7c'
WORKER='10.100.34.18-A100:gpu4,5,6,7'
TEACHER_WORKER='10.100.34.18-A100:gpu0,1,2,3'
PRODUCER='bb9fb313fca94978973795cb3fd327e0'
TEACHER_FLOOR=454501766510
RAW_FOUR=37353806804
EVIDENCE_RESERVE=17179869184
# Reserve metadata and its archive copy, as well as original raw input/failure copy.
POST_INPUT_FREE=2*RAW_FOUR+2*EVIDENCE_RESERVE
BASE=Path('/Volumes/Data/test/recover-before-fuse')
ASSETS={
 'paired-runtime-job':{'bytes':1791462,'sha256':'da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'},
 'full-original-namespace':{'bytes':3249817600,'sha256':'9828a7f1f42dce2453097058550948eaa9d116fa8523902bbeb3f8bdfdff6268'}}
GPU_IDS={'4c2f5864-985f-a768-63f4-8e018a8722fb','decfb0b5-3433-6a46-d51f-e3e295928133','fb345e2e-e231-9037-fbd3-ba0218db9997','fca4bf43-c561-4454-5a83-74680cf58784'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def canonical(value):return str(uuid.UUID(str(value).removeprefix('GPU-')))
def durable(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def fetch(artifact,path,expected):
 import requests
 from clearml.backend_api.session import Session
 from urllib.parse import urlsplit
 assert artifact.size==expected['bytes'] and artifact.hash==expected['sha256']
 url=urlsplit(artifact.url);assert url.scheme=='http' and url.netloc=='10.100.34.118:8081' and not url.username and not url.password and not url.fragment
 h=hashlib.sha256();n=0
 with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as r:
  assert r.status_code==200;r.raw.decode_content=False
  with Path(path).open('xb') as f:
   for block in iter(lambda:r.raw.read(4*1024**2),b''):
    n+=len(block);assert n<=expected['bytes'];h.update(block);f.write(block)
 assert n==expected['bytes'] and h.hexdigest()==expected['sha256']
def extract_regular(archive,destination,expected=None):
 destination.mkdir(parents=True,exist_ok=False);seen=set();total=0
 with tarfile.open(archive,'r|*') as ar:
  for member in ar:
   rel=PurePosixPath(member.name);assert member.isfile() and not rel.is_absolute() and '..' not in rel.parts and '\\' not in member.name and member.name not in seen
   if expected is not None:assert member.name in expected and member.size==expected[member.name]['bytes']
   path=destination/rel;path.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
   with ar.extractfile(member) as src,path.open('xb') as dst:
    for block in iter(lambda:src.read(4*1024**2),b''):h.update(block);n+=len(block);dst.write(block)
   assert n==member.size
   if expected is not None:assert h.hexdigest()==expected[member.name]['sha256']
   path.chmod(0o444);seen.add(member.name);total+=n
 if expected is not None:assert seen==set(expected)
 return dict(files=len(seen),bytes=total)

# The queue has two consumers. Bind identity to the actual claimant, not queue order.
A100_QUEUE='9350f33af13a448da8339eb7bea52fdf'
A100_EIGHT='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
A100_GROUPS={
 '10.100.34.18-A100:gpu0,1,2,3':[
  '34b2e1f1-f1e9-9b47-b959-25a229ad3f8c','61cda1ee-cb79-9c9c-16fe-8e77bc60c51f',
  '805b5ff4-452d-24ef-5ceb-cf0531a9e6dc','1127a71f-f719-b690-0ba8-964a5aae51a1'],
 '10.100.34.18-A100:gpu4,5,6,7':[
  '4c2f5864-985f-a768-63f4-8e018a8722fb','decfb0b5-3433-6a46-d51f-e3e295928133',
  'fb345e2e-e231-9037-fbd3-ba0218db9997','fca4bf43-c561-4454-5a83-74680cf58784']}
def resolve_four_group(plan,worker):
 assert plan['allowed_workers']==sorted(A100_GROUPS)
 assert plan['admitted_A100_physical_UUIDs']==A100_GROUPS
 assert worker in A100_GROUPS,'not an authorized four-A100 worker'
 opposite=next(x for x in A100_GROUPS if x!=worker)
 selected={canonical(x) for x in A100_GROUPS[worker]}
 reserved={canonical(x) for x in A100_GROUPS[opposite]}
 assert len(selected)==len(reserved)==4 and not selected.intersection(reserved)
 return selected,reserved,opposite
def validate_worker_ownership(workers,now,selected=None,task_id=None):
 assert (selected is None)==(task_id is None)
 if selected is not None:assert selected in A100_GROUPS and task_id
 expected=set(A100_GROUPS)|{A100_EIGHT};seen=set();observed=[];idle=[]
 assert len(A100_GROUPS)==2
 sets=[{canonical(x) for x in group} for group in A100_GROUPS.values()]
 assert all(len(x)==4 for x in sets) and not sets[0].intersection(sets[1])
 for row in workers:
  worker=row['id'];queues={q['id'] for q in row.get('queues',[])}
  if A100_QUEUE in queues:assert worker in A100_GROUPS,'unsupported shared-queue consumer'
  if not worker.startswith('10.100.34.18-A100:gpu'):continue
  assert worker in expected and worker not in seen,'unknown or duplicate A100 worker'
  age=(now-datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds()
  assert 0<=age<120,'stale worker observation'
  if worker in A100_GROUPS:assert A100_QUEUE in queues,'four-GPU queue binding changed'
  active=row.get('task');active=active.get('id') if isinstance(active,dict) else active
  if worker==A100_EIGHT:assert not active,'eight-GPU task overlaps both four-GPU groups'
  elif worker==selected:assert active==task_id,'claimant task differs'
  elif not active:idle.append(worker)
  seen.add(worker);observed.append(dict(worker=worker,task=active))
 assert seen==expected,'missing A100 worker evidence'
 if selected is None:assert idle,'no idle four-GPU group'
 return observed
def validate_claim_resources(plan,worker,resources):
 selected,reserved,opposite=resolve_four_group(plan,worker)
 assert resources['selected_worker']==worker
 assert resources['reserved_A100_worker']==opposite
 assert resources['legacy_teacher_reserved_field_role']=='opposite_A100_group_reservation_not_current_teacher_binding'
 devices=resources['devices'];assert len(devices)==4
 assert [r['logical_index'] for r in devices]==list(range(4))
 assert {canonical(r['uuid']) for r in devices}==selected
 assert {canonical(x) for x in resources['teacher_reserved_physical_UUIDs']}==reserved
 assert {canonical(x) for x in resources['reserved_A100_physical_UUIDs']}==reserved
 return True

def admit(task,plan,workspace):
 from clearml import Task
 worker_id=os.environ.get('CLEARML_WORKER_ID')
 selected_ids,reserved_ids,reserved_worker=resolve_four_group(plan,worker_id)
 teacher=Task.get_task(task_id=TEACHER);teacher.reload();assert str(teacher.status) in ('in_progress','completed') and teacher.data.last_worker==TEACHER_WORKER
 tp=json.loads(teacher.get_parameters()['General/plan']);mapping=tp['admitted_worker_GPU_UUIDs']
 for name,ids in A100_GROUPS.items():assert {canonical(x) for x in mapping[name]}==set(ids)
 # This legacy downstream field reserves the opposite A100 group.
 # It is explicitly not a claim about the current teacher's execution location.
 teacher_ids=reserved_ids
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 for line in raw.splitlines():
  if line.strip():assert canonical(line.split(',')[0].strip()) not in selected_ids,'selected GPU already has compute work'
 import torch
 assert torch.cuda.is_available() and torch.cuda.device_count()==4
 devices=[]
 for index in range(4):
  props=torch.cuda.get_device_properties(index);assert 'A100' in props.name and props.total_memory>=39*1024**3 and torch.cuda.get_device_capability(index)==(8,0)
  devices.append(dict(logical_index=index,uuid=canonical(props.uuid),name=props.name,total_memory=props.total_memory))
 assert {x['uuid'] for x in devices}==selected_ids
 affinity=sorted(os.sched_getaffinity(0));assert len(affinity)>=32
 memory={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapFree:'))}
 assert memory['MemAvailable']>=64*1024**3,'four-rank start headroom not satisfied'
 # Include actual namespace transport, unpacked inputs, job transport and sources.
 pre_free=POST_INPUT_FREE+3249817600+ASSETS['paired-runtime-job']['bytes']+plan['job_unpacked_bytes']
 free=shutil.disk_usage(workspace).free;assert free>=pre_free
 from clearml.backend_api.session import Session
 response=Session().send_request('workers','get_all',json={});response.raise_for_status();body=response.json();assert body['meta']['result_code']==200
 observed=validate_worker_ownership(body['data']['workers'],datetime.datetime.now(datetime.timezone.utc),selected=worker_id,task_id=task.id)
 return dict(selected_worker=worker_id,reserved_A100_worker=reserved_worker,reserved_A100_physical_UUIDs=sorted(reserved_ids),legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding',qualification_scope='original_four_A100_paired_semantic_audit',torch_version=torch.__version__,torch_CUDA_version=torch.version.cuda,devices=devices,teacher_reserved_physical_UUIDs=sorted(teacher_ids),CPU_affinity=affinity,available_memory=memory,disk_free=free,required_pre_input_free=pre_free,required_post_input_free=POST_INPUT_FREE,observed_A100_workers=observed,inherited_thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},added_CPU_RAM_limits=False,teacher_modified=False)
def storage_workspace(task):
 mount=Path('/clearml_agent_cache')
 assert mount.is_dir() and not mount.is_symlink()
 assert mount.stat().st_dev!=Path('/').stat().st_dev,'large storage must be a separate filesystem'
 # Preserve frozen original paths; reserve their bytes and teacher space on root.
 root_required=TEACHER_FLOOR+3188374977+EVIDENCE_RESERVE
 assert shutil.disk_usage('/').free>=root_required,'root teacher/input reserve not satisfied'
 assert shutil.disk_usage(mount).free>=112335929331,'original large-workspace floor not satisfied'
 assert len(task.id)==32 and all(c in '0123456789abcdef' for c in task.id)
 workspace=mount/('rbf-full46-'+task.id)
 workspace.mkdir(mode=0o700,exist_ok=False)
 assert workspace.stat().st_dev==mount.stat().st_dev
 tmp=workspace/'tmp';tmp.mkdir(mode=0o700)
 os.environ['TMPDIR']=str(tmp);os.environ['TMP']=str(tmp);os.environ['TEMP']=str(tmp)
 tempfile.tempdir=str(tmp)
 durable(workspace/'storage-routing.json',dict(workspace=str(workspace),temporary_directory=str(tmp),original_namespace=str(BASE),root_required_free_bytes=root_required,root_free_bytes=shutil.disk_usage('/').free,workspace_required_free_bytes=112335929331,workspace_free_bytes=shutil.disk_usage(workspace).free,teacher_reserve_unchanged=True,namespace_relocated=False,cleanup_performed=False))
 return workspace
def materialize_original_namespace(job,base):
 job=Path(job);base=Path(base);manifest_path=job/'gates/manifest.json'
 expected=json.loads((job/'source-pins.json').read_bytes())['gates/manifest.json']
 assert sha(manifest_path)==expected
 manifest=json.loads(manifest_path.read_bytes());assert len(manifest['files'])==5 and manifest['total_bytes']==18905
 source_pins=json.loads((job/'source-pins.json').read_bytes());frozen_names=sorted(n for n in source_pins if n.startswith('frozen/'))
 assert len(frozen_names)==25
 frozen_rows=[]
 for name in frozen_names:
  relative=PurePosixPath(name).relative_to('frozen');assert not relative.is_absolute() and '..' not in relative.parts
  source=job/name;target=base/'source-freezes'/relative
  assert not any(q.is_symlink() for q in (source,*source.parents,target,*target.parents))
  raw=source.read_bytes();assert hashlib.sha256(raw).hexdigest()==source_pins[name]
  if target.exists():assert target.is_file() and target.read_bytes()==raw
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   target.chmod(0o444)
  assert target.stat().st_size==len(raw) and sha(target)==source_pins[name]
  frozen_rows.append(dict(source=name,destination='source-freezes/'+str(relative),bytes=len(raw),sha256=source_pins[name]))
 assert sum(r['bytes'] for r in frozen_rows)==255791
 roles=set();seen=set();rows=[]
 for row in manifest['files']:
  rel=PurePosixPath(row['bundle_relative_path'])
  assert not rel.is_absolute() and '..' not in rel.parts and str(rel) not in seen
  assert str(BASE/rel)==row['path']
  source=job/'gates'/rel;target=base/rel
  assert not any(q.is_symlink() for q in (source,*source.parents,target,*target.parents))
  raw=source.read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  if target.exists():assert target.is_file() and target.read_bytes()==raw
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   target.chmod(0o444)
  assert target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
  seen.add(str(rel));roles.add(row['role']);rows.append(dict(row))
 assert roles=={'gate','action_gate','own_gate','feature_gate','capacity_gate'} and len(seen)==5
 from verify_semantic_gate_runtime_binding_candidate import verify
 original=verify(base,manifest_path,expected)
 assert original['verified_files']==5 and original['verified_bytes']==18905 and original['gate_receipt_bytes_bound'] is True
 return dict(original_manifest_SHA256=expected,files=rows,frozen_original_files=frozen_rows,materialized_original_files=30,materialized_original_bytes=274696,original_frozen_binding=original,all_five_original_receipt_bytes_materialized=True,numeric_or_model_acceptance=False)

def verify_cuda_module_closure(job,workspace):
 # No database/model inputs; use the exact interpreter and cwd of the later child.
 root=Path(job)/'cuda-fresh';pins=json.loads((Path(job)/'source-pins.json').read_bytes())
 names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
 for name in names:assert sha(root/name)==pins['cuda-fresh/'+name]
 assert pins['cuda-fresh/frozen_cpu_reference.py']==pins['cuda-fresh/oracle.py']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 assert (root/'frozen_cpu_reference.py').read_bytes()==(root/'oracle.py').read_bytes()
 code="""
from pathlib import Path
import sys,json,hashlib
import independent_batched_history as backend
import frozen_cpu_reference as original
import full_sequence_GPU_candidate as candidate
import bulk_kernel_candidate as bulk
root=Path.cwd();assert Path(original.__file__).resolve()==root/'frozen_cpu_reference.py'
assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
assert original.ATOL==original.RTOL==candidate.ATOL==candidate.RTOL==1e-8
bulk.make_kernel(candidate.Kernel)
print(json.dumps(dict(only_module_import_and_source_checks=True,original_CPU_reference_loaded=True,NumPy=sys.modules['numpy'].__version__,GPU_or_model_or_database_math_executed=False,full_numeric_acceptance=False)))
"""
 run=subprocess.run([sys.executable,'-B','-c',code],cwd=root,env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True)
 result=dict(exit=run.returncode,stdout=run.stdout,stderr=run.stderr,source_files={n:pins['cuda-fresh/'+n] for n in names},numerical_or_model_inputs_supplied=False)
 durable(Path(workspace)/'cuda-module-preflight.json',result)
 assert run.returncode==0,run.stderr
 observed=json.loads(run.stdout);assert observed['original_CPU_reference_loaded'] is True and observed['GPU_or_model_or_database_math_executed'] is False
 return result

def main():
 assert not sys.flags.optimize
 from clearml import Task
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='original full46 paired semantic audit candidate',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=HOST)
 plan=json.loads(task.get_parameters()['General/plan']);assert sha(__file__)==plan['bootstrap_sha256']
 workspace=storage_workspace(task);report=dict(full_forest_accepted=False,full46_numeric_receipt_coverage_complete=False,teacher_modified=False,automatic_retry=False)
 try:
  report['resources']=admit(task,plan,workspace);durable(workspace/'resources.json',report['resources']);print(json.dumps(dict(stage='resource_admission_passed',disk_free=report['resources']['disk_free'])),flush=True)
  publisher=Task.get_task(task_id=plan['publication_task']);publisher.reload();assert str(publisher.status)=='completed'
  job_publisher=Task.get_task(task_id=plan['job_publication_task']);job_publisher.reload();assert str(job_publisher.status)=='completed'
  for name,spec in ASSETS.items():
   if name!='paired-runtime-job':continue
   owner=job_publisher if name=='paired-runtime-job' else publisher
   fetch(owner.artifacts[name],workspace/(name+'.tar'),spec);print(json.dumps(dict(stage='asset_SHA_passed',name=name,bytes=spec['bytes'])),flush=True)
  job=workspace/'job';job_extent=extract_regular(workspace/'paired-runtime-job.tar',job);assert job_extent['bytes']==plan['job_unpacked_bytes']
  pins=json.loads((job/'source-pins.json').read_bytes());sys.path.insert(0,str(job));os.environ['PYTHONDONTWRITEBYTECODE']='1'
  from paired_rank_entry_candidate import validate_source_bundle
  validate_source_bundle(job,pins)
  report['module_import_preflight']=verify_cuda_module_closure(job,workspace);print(json.dumps(dict(stage='cuda_fresh_dependency_import_passed',source_files=6,numeric_acceptance=False)),flush=True)
  fetch(publisher.artifacts['full-original-namespace'],workspace/'full-original-namespace.tar',ASSETS['full-original-namespace']);print(json.dumps(dict(stage='asset_SHA_passed',name='full-original-namespace',bytes=ASSETS['full-original-namespace']['bytes'])),flush=True)
  manifest=json.loads((job/'full-original-namespace-union-manifest-20261024.json').read_bytes());expected={r['bundle_relative_path']:r for r in manifest['files']}
  assert len(expected)==32696 and manifest['total_bytes']==3188374977 and not BASE.exists()
  extent=extract_regular(workspace/'full-original-namespace.tar',BASE,expected);assert extent==dict(files=32696,bytes=3188374977)
  durable(workspace/'namespace-readback.json',dict(extent,manifest_sha256=sha(job/'full-original-namespace-union-manifest-20261024.json'),all_original_member_SHA_passed=True))
  report['gate_receipts']=materialize_original_namespace(job,BASE);durable(workspace/'original-gates-materialization.json',report['gate_receipts']);print(json.dumps(dict(stage='original_namespace_materialized',files=30,bytes=274696)),flush=True)
  assert shutil.disk_usage(workspace).free>=POST_INPUT_FREE
  producer=Task.get_task(task_id=PRODUCER);producer.reload();assert str(producer.status)=='completed'
  contract=json.loads((job/'sequential-rank-execution-contract-v3-20261019.json').read_bytes());artifacts={}
  for rank in range(8):
   name='replay-rank'+str(rank);a=producer.artifacts[name];spec=contract['ranks'][rank]['artifact'];assert a.size==spec['bytes'] and a.hash==spec['sha256'];artifacts[name]=dict(url=a.url,bytes=a.size,sha256=a.hash)
  request=dict(attempt_id=task.id,source_pins=pins,producer_id=PRODUCER,producer_status='completed',artifacts=artifacts,environment_contract=report['resources'],joint_storage_policy=dict(teacher_required_free_bytes=TEACHER_FLOOR,global_free_reserve_bytes=EVIDENCE_RESERVE))
  req=workspace/'request.json';durable(req,request)
  from four_lane_coordinator_candidate import run_child_to_completion
  command=[sys.executable,'-u',str(job/'run_paired_pipeline_candidate.py'),'--request',str(req),'--request-sha256',sha(req),'--root',str(job),'--base',str(BASE),'--out',str(workspace/'attempt'),'--old-rank0',str(job/'reuse/rank0-verification.json')]
  code=run_child_to_completion(command,cwd=job,env=os.environ.copy());report['pipeline_exit_code']=code
  assert code==0
  result=json.loads((workspace/'attempt/aggregate/cohort-coverage.json').read_bytes());assert result['sequences']==46 and result['events']==7445 and result['reference_rows']==225177
  report['full46_numeric_receipt_coverage_complete']=True
 except BaseException:
  report['error']=traceback.format_exc();raise
 finally:
  durable(workspace/'bootstrap-result.json',report)
  # Preserve/readback is produced by the pipeline after its verifier children exit.
  # Do not delete original directories, including when upload or preservation fails.
  uploads=[('cuda-module-preflight',workspace/'cuda-module-preflight.json'),('original-gates-materialization',workspace/'original-gates-materialization.json'),('storage-routing',workspace/'storage-routing.json'),('execution-request',workspace/'request.json'),('bootstrap-result',workspace/'bootstrap-result.json'),('resources',workspace/'resources.json'),('namespace-readback',workspace/'namespace-readback.json'),('attempt-preservation',workspace/'attempt-preserved.tar'),('attempt-preservation-readback',workspace/'attempt-preserved.tar.readback.json'),('attempt-preservation-error',workspace/'attempt-preservation-error.json')]
  errors=[]
  for name,path in uploads:
   if not path.exists():continue
   try:assert task.upload_artifact(name,artifact_object=str(path),delete_after_upload=False,wait_on_upload=True,retries=0)
   except BaseException as exc:errors.append(dict(artifact=name,error=repr(exc)))
  if errors:raise RuntimeError('registered artifact upload incomplete; retain workspace: '+json.dumps(errors))
if __name__=='__main__':main()
