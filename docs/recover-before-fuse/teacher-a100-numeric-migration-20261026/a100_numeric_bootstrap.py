"""Prepared only: run after the separately authorized input publication/readback.
Retains all input archives, expanded databases and reports on the work filesystem.
Numerical code is byte-pinned, one independent process per sequence, four lanes.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,subprocess,sys,tarfile,time,shutil,traceback,concurrent.futures,threading
from pathlib import Path,PurePosixPath
import requests,psutil
from clearml import Task
from clearml.backend_api.session import Session
PACKAGE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
PACKAGE_BYTES=38287360
MANIFEST_SHA='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'
RESERVE=454501766510
MINIMUM_FREE=700*1024**3

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def emit(**v):print(json.dumps(v),flush=True)
def write(path,v):
 with path.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def fetch(url,path,digest,size):
 assert url.startswith('http://10.100.34.118:8081/'), 'Only authorized file server'
 h=hashlib.sha256();n=0
 with requests.get(url,headers={'Authorization':'Bearer '+Session().token,'Accept-Encoding':'identity'},stream=True,timeout=(20,120),allow_redirects=False) as r:
  assert r.status_code==200
  r.raw.decode_content=False
  with path.open('xb') as f:
   for b in iter(lambda:r.raw.read(4*1024**2),b''):f.write(b);h.update(b);n+=len(b)
 assert n==size and h.hexdigest()==digest

def main():
 assert not sys.flags.optimize and sys.platform=='linux'
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 full46 independent numeric A100',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 params=task.get_parameters();url=params['General/input_url']
 assert params['General/input_sha256']==PACKAGE_SHA
 worker=os.environ['CLEARML_WORKER_ID'];assert worker in ('10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7')
 def command(args):return subprocess.check_output(args,text=True,timeout=30)
 gpu=command(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']);visible=set(gpu.split());assert len(visible)==4
 active=command(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']);assert not (visible & set(active.split()))
 os.environ['NVIDIA_VISIBLE_DEVICES']='void'
 import numpy
 assert numpy.__version__=='1.26.4'
 base=Path('/clearml_agent_cache');assert base.is_dir() and os.access(base,os.W_OK)
 assert base.stat().st_dev!=Path('/').stat().st_dev
 assert shutil.disk_usage(base).free>MINIMUM_FREE
 assert psutil.virtual_memory().available>32*1024**3 and len(os.sched_getaffinity(0))>=4
 root=base/('teacher-full46-independent-'+task.id);root.mkdir(exist_ok=False)
 os.environ['TMPDIR']=str(root/'tmp');(root/'tmp').mkdir();(root/'outputs').mkdir();(root/'archives').mkdir()
 package=root/'inputs.tar';fetch(url,package,PACKAGE_SHA,PACKAGE_BYTES)
 stage=root/'driver';stage.mkdir()
 with tarfile.open(package) as archive:
  for member in archive:
   name=PurePosixPath(member.name);assert member.isfile() and len(name.parts)==1 and name.name not in ('','.','..')
   dest=stage/name.name
   with dest.open('xb') as f:shutil.copyfileobj(archive.extractfile(member),f)
 sys.path.insert(0,str(stage))
 from run_mixed_teacher_numeric import read_manifest
 manifest=stage/'input-manifest.json';data=read_manifest(manifest,MANIFEST_SHA)
 transport=json.loads((stage/'archive-transport.json').read_bytes());assert set(transport)=={r['sequence_id'] for r in data['rows']}
 runtime=stage/'runtime-and-references.tar.gz'
 assert sha(runtime)=='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
 refs=root/'references';refs.mkdir()
 with tarfile.open(runtime) as archive:
  for member in archive:
   if member.name.startswith('references/'):
    name=PurePosixPath(member.name);assert member.isfile() and len(name.parts)==2 and name.name not in ('','.','..')
    with (refs/name.name).open('xb') as f:shutil.copyfileobj(archive.extractfile(member),f)
 admission={'purpose':'independent_teacher_numeric','resource_admission_passed':True,'input_manifest_sha256':MANIFEST_SHA,'CUDA_disabled':True,'CPU_affinity':sorted(os.sched_getaffinity(0)),'reserved_shared_disk_bytes':RESERVE,'worker':worker,'physical_GPU_UUIDs':sorted(visible),'work_free_bytes':shutil.disk_usage(base).free,'available_RAM':psutil.virtual_memory().available,'parallel_sequences':4,'numpy':numpy.__version__,'cleanup':False}
 admission_path=root/'resource-admission.json';write(admission_path,admission);admission_sha=sha(admission_path);task.upload_artifact('resource-admission',artifact_object=str(admission_path),wait_on_upload=True)
 def one(row):
  sid=row['sequence_id'];source=transport[sid];assert source['sha256']==row['archive_sha256'] and source['bytes']==row['archive_bytes']
  folder=root/'archives'/row['source_task'];folder.mkdir(exist_ok=True)
  path=folder/(row['artifact']+'.tar.gz');fetch(source['url'],path,source['sha256'],source['bytes']);emit(phase='sequence_input_SHA_passed',sequence=sid)
  output=root/'outputs'/sid;log=root/(sid+'.log');start=time.monotonic()
  commandline=[sys.executable,'-u',str(stage/'run_mixed_teacher_numeric.py'),'--manifest',str(manifest),'--manifest-sha256',MANIFEST_SHA,'--sequence',sid,'--runtime-package',str(runtime),'--reference-bundle',str(refs),'--output',str(output),'--resource-admission',str(admission_path),'--resource-admission-sha256',admission_sha,'--archive-root',str(root/'archives')]
  with log.open('x') as stream:
   process=subprocess.Popen(commandline,stdout=stream,stderr=subprocess.STDOUT,env=os.environ.copy())
   while True:
    try:code=process.wait(timeout=60);break
    except subprocess.TimeoutExpired:
     try:
      p=psutil.Process(process.pid);cpu=p.cpu_times();emit(phase='sequence_independent_running',sequence=sid,wall_seconds=time.monotonic()-start,CPU_seconds=cpu.user+cpu.system,RSS_bytes=p.memory_info().rss)
     except psutil.NoSuchProcess:pass
  task.upload_artifact('log-'+sid,artifact_object=str(log),wait_on_upload=True)
  if (output/'execution.json').exists():task.upload_artifact('execution-'+sid,artifact_object=str(output/'execution.json'),wait_on_upload=True)
  assert code==0, 'Independent sequence failed '+sid
  report=output/'independent-targets.json';assert report.is_file()
  task.upload_artifact('independent-targets-'+sid,artifact_object=str(report),wait_on_upload=True)
  emit(phase='sequence_independent_complete',sequence=sid,wall_seconds=time.monotonic()-start)
  return {'sequence_id':sid,'path':sid+'/independent-targets.json','sha256':sha(report)}
 # Failure prevents new sequences; already running sequences finish and preserve evidence.
 stopped=threading.Event()
 def lane(rows):
  completed=[]
  for row in rows:
   if stopped.is_set():break
   try:completed.append(one(row))
   except BaseException:
    stopped.set();raise
  return completed
 rows=sorted(data['rows'],key=lambda r:r['sequence_id']);reports=[];errors=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(lane,rows[i::4]) for i in range(4)]
  for f in concurrent.futures.as_completed(futures):
   try:reports.extend(f.result())
   except BaseException:errors.append(traceback.format_exc())
 # Reconstruct partial success from sealed reports even when a lane later failed.
 reports=[{'sequence_id':f.parent.name,'path':f.parent.name+'/independent-targets.json','sha256':sha(f)} for f in sorted((root/'outputs').glob('*/independent-targets.json'))]
 write(root/'orchestration.json',{'errors':errors,'completed_report_count':len(reports),'automatic_retry':False,'cleanup':False});task.upload_artifact('orchestration',artifact_object=str(root/'orchestration.json'),wait_on_upload=True)
 assert not errors, errors
 index=root/'report-index.json';write(index,{'reports':sorted(reports,key=lambda r:r['sequence_id'])});join=root/'full46-numeric-join.json'
 subprocess.run([sys.executable,str(stage/'join_mixed_teacher_numeric.py'),'--manifest',str(manifest),'--manifest-sha256',MANIFEST_SHA,'--report-index',str(index),'--report-index-sha256',sha(index),'--report-root',str(root/'outputs'),'--output',str(join)],check=True)
 for name,path in [('report-index',index),('full46-numeric-join',join)]:task.upload_artifact(name,artifact_object=str(path),wait_on_upload=True)
 task.close()
if __name__=='__main__':main()
