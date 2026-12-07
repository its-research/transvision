"""3090 route override for the same once-only CPU control. No local task creation."""
PLAN={'kind': 'teacher_cache_control_launch_inputs_v1', 'assets': {'code': {'registry': '57e4f441197c43c0b9485ccbde1afe8e', 'url': 'http://10.100.34.118:8081/Thesis/Recover-Before-Fuse/Diagnostics/teacher3407%20witness%20cache%20v2%20approved%20publication%20only%2020261027.57e4f441197c43c0b9485ccbde1afe8e/artifacts/frozen-cache-control-v2/linux-prefix-cache-control-inputs.tar.gz', 'bytes': 735836, 'sha256': '86d7addade53df467ed6dad9d8510a7e55bab15aada89a2c462bf3cfb3530882', 'member_count': 19}, 'compressed_database': {'registry': '80c2358306e34605a75856df99571b32', 'url': 'http://10.100.34.118:8081/Thesis/Recover-Before-Fuse/Diagnostics/teacher%20cache%20original8-event%20DB%20authorized%20publication%20only%2020261027.80c2358306e34605a75856df99571b32/artifacts/original-sealed-control-database/original-sealed-eight-event-control.sqlite.gz', 'bytes': 9496887, 'sha256': '9b1bcaa71b4949366f1e477bce40edfb9ba98acac81b11830988d341c428ada9', 'decoded_bytes': 57012224, 'decoded_sha256': '673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'}}, 'control_manifest_sha256': '76a8a477f9e7dadc07dc96d02377368586963cc431aca5fe88549c64e4d08b7f', 'control_entry_sha256': '167b16524c9c227a4110bac9b3e50f85ed0dd88e6d87ca9c9f1ae1fcbfd328c2', 'container_image': 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb', 'numpy': '1.26.4', 'events': 8, 'labels': 26049, 'atol': 1e-08, 'rtol': 1e-08, 'existing_shared_disk_reserve_bytes': 0, 'route': '3090 CPU-only control per latest human instruction', 'A100_teacher_specific_reserve_not_applied_to_separate_3090_host': True}
PLAN_SHA='38b6cb16352f2f9e0b21f747759bd25a74e028dcf80bc91f5852752d7d8d8cc0'
from pathlib import Path, PurePosixPath
import datetime,gzip,hashlib,json,os,platform,re,shutil,subprocess,sys,tarfile
HOST='http://10.100.34.118:8081'
WORKERS=('10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7')
EIGHT='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
SCOPE='one_Linux_CPU_original_cached_8_event_control_after_fresh_admission'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()
def save(path,value):
 with Path(path).open('x') as f:f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def validate_authorization(auth,entry_sha):
 assert auth['direct_human_approval_received'] is True and auth['scope']==SCOPE
 assert auth['execution_count']==1 and auth['entry_sha256']==entry_sha
 assert auth['launch_inputs_sha256']==PLAN_SHA
 assert auth['teacher_mutation_authorized'] is False and auth['source_deletion_authorized'] is False
 return True
def validate_ownership(resource,worker,task_id,visible,workers):
 assert resource['purpose']=='teacher_witness_payload_cache_control'
 assert resource['independently_verified_physical_UUID_map'] is True
 assert len(resource['physical_mapping_source_sha256'])==64
 mapping={k:set(v) for k,v in resource['worker_UUID_map'].items()}
 assert set(mapping)==set(WORKERS)|{EIGHT}
 assert all(len(mapping[k])==4 and len(resource['worker_UUID_map'][k])==4 for k in WORKERS)
 assert all(re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',value) for values in mapping.values() for value in values)
 assert not (mapping[WORKERS[0]]&mapping[WORKERS[1]])
 assert mapping[EIGHT]==mapping[WORKERS[0]]|mapping[WORKERS[1]] and len(mapping[EIGHT])==8
 assert set(resource['allowed_worker_ids'])==set(WORKERS) and worker in resource['allowed_worker_ids'] and visible==mapping[worker]
 own=False
 for row in workers:
  ident=row['id'];active=row.get('task');active_id=active.get('id') if isinstance(active,dict) else active
  if ident==worker:assert active_id==task_id;own=True
  if active_id==task_id:assert ident==worker, 'same task appears on another physical worker'
  if ident.startswith('10.100.34.27-3090:') and active_id and active_id!=task_id:
   assert ident in mapping and not (mapping[ident]&visible), 'physical GPU intersection with active worker'
 assert own
 return True
def main():
 assert not sys.flags.optimize and sys.platform=='linux' and platform.machine()=='x86_64'
 assert os.environ.get('CLEARML_TASK_ID'), 'Only a separately authorized ClearML task may execute this entry'
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 task_id=os.environ['CLEARML_TASK_ID'];task=Task.get_task(task_id=task_id);task.reload();params=task.get_parameters()
 entry_sha=hashlib.sha256(task.data.script.diff.encode()).hexdigest()
 assert params['General/entry_sha256']==entry_sha
 auth=json.loads(params['General/execution_authorization_json'])
 assert hashlib.sha256(canonical(auth)).hexdigest()==params['General/execution_authorization_sha256']
 validate_authorization(auth,entry_sha)
 resource=json.loads(params['General/resource_plan_json'])
 assert hashlib.sha256(canonical(resource)).hexdigest()==params['General/resource_plan_sha256']
 assert resource['execution_authorization_sha256']==params['General/execution_authorization_sha256']
 container=task.data.container;assert isinstance(container,dict) and container['image']==PLAN['container_image']
 worker=os.environ['CLEARML_WORKER_ID'];assert worker in WORKERS
 query=lambda args:subprocess.check_output(args,text=True,timeout=30)
 visible=set(query(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).split());assert len(visible)==4
 active=set(query(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).split());assert not (active&visible)
 session=Session();rows=session.send_request('workers','get_all',json={}).json()['data']['workers']
 validate_ownership(resource,worker,task_id,visible,rows)
 os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 import numpy
 assert numpy.__version__==PLAN['numpy']=='1.26.4'
 available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert available>=2*1024**3
 base=Path('/clearml_agent_cache');assert base.is_dir() and os.access(base,os.W_OK) and base.stat().st_dev!=Path('/').stat().st_dev
 assert shutil.disk_usage(base).free>=PLAN['existing_shared_disk_reserve_bytes']+1024**3
 root=base/('teacher-payload-cache-control-'+task_id);assert not root.exists();root.mkdir()
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher original/cached full8 CPU control',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=HOST)
 assert task.id==task_id
 try:
  def fetch(asset,target):
   assert asset['url'].startswith(HOST+'/');h=hashlib.sha256();n=0
   with requests.get(asset['url'],headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
    assert response.status_code==200 and response.headers.get('Content-Encoding','identity') in ('','identity');response.raw.decode_content=False
    with target.open('xb') as f:
     for block in iter(lambda:response.raw.read(1024**2),b''):n+=len(block);assert n<=asset['bytes'];h.update(block);f.write(block)
   assert n==asset['bytes'] and h.hexdigest()==asset['sha256'] and sha(target)==asset['sha256']
  code=root/'code.tar.gz';compressed=root/'control.sqlite.gz';fetch(PLAN['assets']['code'],code);fetch(PLAN['assets']['compressed_database'],compressed)
  runtime=root/'runtime';runtime.mkdir();seen=set()
  with tarfile.open(code) as tar:
   for member in tar:
    name=PurePosixPath(member.name);assert member.isfile() and not name.is_absolute() and '..' not in name.parts and member.name not in seen;seen.add(member.name)
    assert 0<=member.size<=16*1024**2
    dest=runtime/str(name);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as f:shutil.copyfileobj(tar.extractfile(member),f,1024**2)
  assert len(seen)==19
  database=root/'control.sqlite';h=hashlib.sha256();n=0;asset=PLAN['assets']['compressed_database']
  with gzip.open(compressed,'rb') as src,database.open('xb') as dst:
   for block in iter(lambda:src.read(1024**2),b''):n+=len(block);assert n<=asset['decoded_bytes'];h.update(block);dst.write(block)
  assert n==asset['decoded_bytes'] and h.hexdigest()==asset['decoded_sha256'] and sha(database)==asset['decoded_sha256']
  entry=runtime/'run_linux_prefix_cache_control_once.py';manifest=runtime/'linux-control-manifest.json'
  assert sha(entry)==PLAN['control_entry_sha256'] and sha(manifest)==PLAN['control_manifest_sha256']
  command=[sys.executable,'-u',str(entry),'--manifest',str(manifest),'--manifest-sha256',PLAN['control_manifest_sha256']]
  with (root/'source-preflight.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
  # Re-read current ownership immediately before any numeric execution.
  visible_now=set(query(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).split());assert visible_now==visible
  active_now=set(query(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).split());assert not (active_now&visible)
  rows=session.send_request('workers','get_all',json={}).json()['data']['workers'];validate_ownership(resource,worker,task_id,visible_now,rows)
  available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024;assert available>=2*1024**3
  assert shutil.disk_usage(root).free>=PLAN['existing_shared_disk_reserve_bytes']+1024**3
  admission={'purpose':'teacher_witness_payload_cache_control','resource_admission_passed':True,'CUDA_disabled':True,'CPU_affinity':sorted(os.sched_getaffinity(0)),'physical_GPU_nonoverlap_verified':True,'physical_GPU_UUIDs':sorted(visible),'worker':worker,'numpy':numpy.__version__,'Python':sys.version,'available_RAM_bytes':available,'current_output_free_bytes':shutil.disk_usage(root).free,'existing_shared_disk_reserve_bytes':PLAN['existing_shared_disk_reserve_bytes'],'resource_plan_sha256':params['General/resource_plan_sha256'],'execution_authorization_sha256':params['General/execution_authorization_sha256'],'launch_entry_sha256':entry_sha}
  admission_path=root/'resource-admission.json';save(admission_path,admission);task.upload_artifact('resource-admission',artifact_object=str(admission_path),wait_on_upload=True)
  outputs=root/'paired-control';command+=['--execute-once','--database',str(database),'--admission',str(admission_path),'--admission-sha256',sha(admission_path),'--output',str(outputs)]
  subprocess.run(command,check=True)
  result=json.loads((outputs/'paired-comparison.json').read_bytes());assert result['complete8_event26049_label_numeric_and_trajectory_pair_exact'] is True and result['full46_accepted'] is False
  assert sha(database)==asset['decoded_sha256'] and sha(code)==PLAN['assets']['code']['sha256']
  task.upload_artifact('paired-control-results',artifact_object=outputs,wait_on_upload=True)
  save(root/'terminal.json',{'at':datetime.datetime.now().astimezone().isoformat(),'control_passed':True,'entry_sha256':entry_sha,'launch_inputs_sha256':PLAN_SHA,'original_live_teacher_modified':False,'full46_accepted':False,'automatic_retry':False,'source_deleted':False})
  task.upload_artifact('terminal',artifact_object=str(root/'terminal.json'),wait_on_upload=True)
 except BaseException as error:
  save(root/'launch-failure.json',{'error':type(error).__name__,'message':str(error),'automatic_retry':False,'all_inputs_and_partial_outputs_preserved':True})
  task.upload_artifact('launch-failure',artifact_object=str(root/'launch-failure.json'),wait_on_upload=True)
  raise
if __name__=='__main__':main()
