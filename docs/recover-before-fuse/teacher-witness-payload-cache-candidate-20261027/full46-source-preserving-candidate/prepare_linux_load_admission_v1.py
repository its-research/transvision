from pathlib import Path
import json,hashlib,datetime
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse');C=D/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate';Q=C/'linux-load-admission-preparation';Q.mkdir(exist_ok=False)
s='''"""Prepared Linux source-load admission only. No teacher numerical execution."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,sys,subprocess,tarfile,traceback,shutil,time
from pathlib import Path,PurePosixPath
from clearml import Task
from clearml.backend_api.session import Session
import requests,psutil
HOST='http://10.100.34.118:8081'
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
OVERLAY_SHA='9d32aa0b5cb45f41b874820cc7fc5526187c719f48ccb608ea86f7f588179c49'
OVERLAY_BYTES=1687784
BASE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
BASE_BYTES=38287360
BASE_URL='BASE_URL_VALUE'
UUIDS={'10.100.34.27-3090:gpu0,1,2,3':{'GPU-f45ecdda-7092-27cb-1351-9e0e1c73fcda','GPU-6b558e17-09cb-e390-5995-b6843f2668a4','GPU-fc2b369d-97cf-71ba-2e0d-f49fd8672157','GPU-8a6415fa-3b83-53bd-8b89-095f8699dee6'},'10.100.34.27-3090:gpu4,5,6,7':{'GPU-84d80f6f-4695-cab6-ed30-d49d58b6d2af','GPU-e89446be-bd2f-592b-c78b-6f640b0aa68d','GPU-a5667d94-e6fd-033a-9c32-91f5e832c1df','GPU-5d86834e-73a4-ba8c-acbf-55ba103f83e2'}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\\n')
def fetch(url,p,digest,size):
 assert url.startswith(HOST+'/')
 n=0;h=hashlib.sha256()
 with requests.get(url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as r:
  assert r.status_code==200;r.raw.decode_content=False
  with p.open('xb') as f:
   for b in iter(lambda:r.raw.read(1024**2),b''):
    n+=len(b);assert n<=size;h.update(b);f.write(b)
 assert n==size and h.hexdigest()==digest and sha(p)==digest

def unpack(p,dest,count):
 dest.mkdir();seen=set()
 with tarfile.open(p) as t:
  for m in t:
   n=PurePosixPath(m.name);assert m.isfile() and len(n.parts)==1 and n.name not in ('','.','..') and m.name not in seen
   seen.add(m.name)
   with (dest/n.name).open('xb') as f:shutil.copyfileobj(t.extractfile(m),f)
 assert len(seen)==count

def ownership(task,worker,visible):
 rows=Session().send_request('workers','get_all',json={}).json()['data']['workers'];own=[w for w in rows if w['id']==worker];assert len(own)==1
 def tid(w):return (w.get('task') or {}).get('id') if isinstance(w.get('task'),dict) else w.get('task')
 assert tid(own[0])==task.id
 for w in rows:
  if w['id']==worker or not tid(w):continue
  if w['id'].startswith('10.100.34.27-3090:gpu'):
   cards={int(x) for x in w['id'].split(':gpu',1)[1].split(',')};ours={int(x) for x in worker.split(':gpu',1)[1].split(',')};assert not cards&ours
 assert set(subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=30).split())==visible
 active=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=30).split());assert not visible&active

CHILD="""from pathlib import Path
import sys,json,importlib.util
stage,root,expectation=map(str,sys.argv[1:]);sys.path.insert(0,stage)
import run_mixed_teacher_numeric as d
root=Path(root);e=d.load_entry(root,expectation);trajectory,binder=e.load_oracles()
assert callable(trajectory.verify_database) and callable(trajectory.numeric.verify_database) and callable(binder)
f=root/'portable_sequence_factors_candidate.py';assert d.sha(f)==e.FACTOR_ENTRY_SHA
spec=importlib.util.spec_from_file_location('load_only_factors',f);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assert callable(module.verify_sequence)
print(json.dumps({'actual_entry_SHA256':d.sha(root/'verify_portable_sequence_targets_candidate.py'),'actual_reader_SHA256':d.sha(root/'independent-storage-v2/compact_teacher_live_reader.py'),'source_expectation_SHA256':expectation,'target_trajectory_factor_modules_loaded':True,'numerical_function_called':False,'database_opened':False}))
"""
def main():
 assert not sys.flags.optimize and sys.platform=='linux'
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher full46 candidate Linux source-load admission',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=HOST)
 params=task.get_parameters();auth_raw=params['General/human_authorization_json'];auth=json.loads(auth_raw)
 assert hashlib.sha256(auth_raw.encode()).hexdigest()==params['General/human_authorization_sha256']
 assert auth['scope']=='publish_overlay_and_one_Linux_source_load_only' and auth['execution_count']==1 and auth['overlay_sha256']==OVERLAY_SHA
 assert auth['bootstrap_sha256']==hashlib.sha256(task.data.script.diff.encode()).hexdigest()
 assert task.data.container['image']==IMAGE
 worker=os.environ['CLEARML_WORKER_ID'];assert worker in UUIDS;visible=UUIDS[worker];ownership(task,worker,visible)
 os.environ['NVIDIA_VISIBLE_DEVICES']='void'
 import numpy
 assert numpy.__version__=='1.26.4'
 base=Path('/clearml_agent_cache');assert base.is_dir() and os.access(base,os.W_OK) and base.stat().st_dev!=Path('/').stat().st_dev
 assert shutil.disk_usage(base).free>1024**3 and psutil.virtual_memory().available>2*1024**3
 root=base/('teacher-candidate-source-load-'+task.id);root.mkdir(exist_ok=False);started=time.monotonic()
 try:
  fetch(params['General/overlay_url'],root/'overlay.tar.gz',OVERLAY_SHA,OVERLAY_BYTES);fetch(BASE_URL,root/'base.tar',BASE_SHA,BASE_BYTES)
  stage=root/'candidate';unpack(root/'overlay.tar.gz',stage,10);unpack(root/'base.tar',root/'base',8)
  inventory=json.loads((stage/'overlay-transport-manifest.json').read_bytes());assert len(inventory['input_files'])==9
  for name,pin in inventory['input_files'].items():
   assert Path(name).name==name and (stage/name).stat().st_size==pin['bytes'] and sha(stage/name)==pin['sha256']
  runtime=root/'base/runtime-and-references.tar.gz';assert sha(runtime)==inventory['required_original_runtime_archive_sha256']
  sys.path.insert(0,str(stage));import run_mixed_teacher_numeric as d
  manifest=stage/'candidate-input-manifest.json';data=d.read_manifest(manifest,inventory['candidate_input_manifest_sha256']);reports=[]
  for i,source in enumerate((d.OLD,d.NEW)):
   work=root/('runtime-'+str(i));expect=d.stage_frozen_runtime(runtime,work,data['source_bindings'],source);assert expect==data['source_expectation_sha256_by_producer'][source]
   ownership(task,worker,visible)
   child=subprocess.run([sys.executable,'-c',CHILD,str(stage),str(work),expect],capture_output=True,text=True,timeout=120)
   log=root/('import-'+str(i)+'.log');log.write_text(child.stdout+child.stderr);task.upload_artifact('import-log-'+str(i),artifact_object=str(log),wait_on_upload=True);assert child.returncode==0
   row=json.loads(child.stdout.strip().splitlines()[-1]);assert row['numerical_function_called'] is False and row['database_opened'] is False;reports.append(dict(row,producer=source))
  proof={'kind':'Linux_full46_candidate_source_load_only','worker':worker,'physical_GPU_UUIDs':sorted(visible),'physical_nonoverlap_checked':True,'CUDA_disabled':True,'numpy':numpy.__version__,'CPU_affinity':sorted(os.sched_getaffinity(0)),'available_RAM_bytes':psutil.virtual_memory().available,'work_free_bytes':shutil.disk_usage(base).free,'overlay_sha256':OVERLAY_SHA,'original_runtime_SHA256':sha(runtime),'candidate_input_manifest_SHA256':sha(manifest),'producers':reports,'wall_seconds':time.monotonic()-started,'Linux_source_load_passed':True,'full46_numeric_accepted':False,'deployment_ready':False,'teacher_modified':False,'automatic_retry':False}
  write(root/'source-load-admission.json',proof);task.upload_artifact('source-load-admission',artifact_object=str(root/'source-load-admission.json'),wait_on_upload=True)
 except BaseException:
  write(root/'failure.json',{'traceback':traceback.format_exc(),'automatic_retry':False,'teacher_modified':False});task.upload_artifact('source-load-failure',artifact_object=str(root/'failure.json'),wait_on_upload=True);raise
 task.close()
if __name__=='__main__':main()
'''
url=json.loads((D/'teacher-a100-numeric-migration-20261026/publication.json').read_bytes())['url'];s=s.replace('BASE_URL_VALUE',url);compile(s,'bootstrap_linux_load_only.py','exec');p=Q/'bootstrap_linux_load_only.py';p.write_text(s)
proof={'at':datetime.datetime.now().astimezone().isoformat(),'bootstrap_path':str(p),'bootstrap_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'syntax_passed':True,'overlay_bytes':1687784,'overlay_sha256':'9d32aa0b5cb45f41b874820cc7fc5526187c719f48ccb608ea86f7f588179c49','original_registered_base_asset_reused':True,'scope':'publish_overlay_and_one_Linux_source_load_only','target':'idle nonoverlapping four-card 3090 ClearML worker, CPU only','full46_numerical_execution_included':False,'teacher_switch_included':False,'publication_authorized':False,'execution_authorized':False,'submitted':False,'deployment_ready':False}
(Q/'preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
