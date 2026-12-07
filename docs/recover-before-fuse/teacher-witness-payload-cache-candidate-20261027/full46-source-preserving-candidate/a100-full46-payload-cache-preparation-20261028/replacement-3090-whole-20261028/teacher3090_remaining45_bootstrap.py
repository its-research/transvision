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
MANIFEST_SHA='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
OVERLAY_SHA='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
OVERLAY_BYTES=11438080
OVERLAY_FILES={'verification-reader.py': {'bytes': 7928, 'sha256': '42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'}, 'verification-entry.py': {'bytes': 17558, 'sha256': '65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75'}, 'run_mixed_teacher_numeric.py': {'bytes': 12626, 'sha256': '9e54e2288ddf5148ae8cf8008e3f90c891332e5a6ccc2d83f74fb8412c4feab3'}, 'candidate-input-manifest.json': {'bytes': 5680547, 'sha256': 'af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'}, 'join_mixed_teacher_numeric.py': {'bytes': 8598, 'sha256': '19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28'}, 'prepare_mixed_numeric_manifest.py': {'bytes': 7858, 'sha256': '1f5abb419499f60fbd9f8de81013320f4a14c654ee896848e0a3e2693d94e61a'}, 'validate_mixed_teacher_receipt.py': {'bytes': 4193, 'sha256': '121fe20066a8cc39e5071def370b569a6e61a257d0509917585269fdc10eedd9'}, 'validate_mixed_native_provenance.py': {'bytes': 1520, 'sha256': '4f01e96d50144ab62ecda5e5178f9bfb1cfae4417aa60a6b00510ad6d9fde23c'}, 'original-input-manifest.json': {'bytes': 5677031, 'sha256': '28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'}}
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


class ProgressRelay:
 """Forward each complete child log line once; never read or modify numeric state."""
 def __init__(self,path,sequence):
  self.path=Path(path);self.sequence=sequence;self.offset=0;self.pending=b''
 def poll(self,final=False):
  if not self.path.exists():return
  size=self.path.stat().st_size
  if size<self.offset:raise RuntimeError('Child log was unexpectedly truncated')
  with self.path.open('rb') as stream:
   stream.seek(self.offset);data=stream.read(1024*1024);self.offset=stream.tell()
  self.pending+=data
  while b'\n' in self.pending:
   line,self.pending=self.pending.split(b'\n',1)
   self.forward(line)
  # Full logs remain on disk; make unusually long non-JSON diagnostic lines bounded.
  while len(self.pending)>65536:
   self.forward(self.pending[:65536],fragment=True);self.pending=self.pending[65536:]
  if final and self.offset==size and self.pending:
   self.forward(self.pending,fragment=True);self.pending=b''
 def forward(self,line,fragment=False):
  if not line:return
  text=line.decode('utf-8',errors='replace')
  try:record=json.loads(text)
  except ValueError:record=None
  emit(phase='sequence_internal_progress' if isinstance(record,dict) else 'sequence_child_log',
       sequence=self.sequence,observed_at=time.time(),child_record=record,child_text=None if isinstance(record,dict) else text,
       partial_line=fragment)

def main():
 assert not sys.flags.optimize and sys.platform=='linux'
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 payload-cache remaining45 3090 whole-host independent audit',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 params=task.get_parameters();url=params['General/input_url']
 assert params['General/input_sha256']==PACKAGE_SHA
 worker=os.environ['CLEARML_WORKER_ID'];assert worker=='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
 def command(args):return subprocess.check_output(args,text=True,timeout=30)
 gpu=command(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']);visible=set(gpu.split());assert len(visible)==8
 active=command(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']);assert not (visible & set(active.split()))

 expected_by_minor={7: 'GPU-5d86834e-73a4-ba8c-acbf-55ba103f83e2', 6: 'GPU-a5667d94-e6fd-033a-9c32-91f5e832c1df', 5: 'GPU-e89446be-bd2f-592b-c78b-6f640b0aa68d', 4: 'GPU-84d80f6f-4695-cab6-ed30-d49d58b6d2af', 3: 'GPU-8a6415fa-3b83-53bd-8b89-095f8699dee6', 2: 'GPU-fc2b369d-97cf-71ba-2e0d-f49fd8672157', 1: 'GPU-6b558e17-09cb-e390-5995-b6843f2668a4', 0: 'GPU-f45ecdda-7092-27cb-1351-9e0e1c73fcda'}
 actual_by_minor={}
 for info in Path('/proc/driver/nvidia/gpus').glob('*/information'):
  fields={line.partition(':')[0].strip():line.partition(':')[2].strip() for line in info.read_text().splitlines() if ':' in line}
  if 'Device Minor' in fields and 'GPU UUID' in fields:actual_by_minor[int(fields['Device Minor'])]=fields['GPU UUID']
 assert actual_by_minor==expected_by_minor and visible==set(expected_by_minor.values())
 response=Session().send_request('workers','get_all',json={'last_seen':120});response.raise_for_status();body=response.json();assert body['meta']['result_code']==200
 own=False;host_workers=[]
 for item in body['data']['workers']:
  if not item['id'].startswith('10.100.34.27-3090:gpu'):continue
  owner=item.get('task');owner=owner.get('id') if isinstance(owner,dict) else owner
  host_workers.append({'worker':item['id'],'task':owner})
  if item['id']==worker:assert owner==task.id;own=True
  else:assert not owner,'Whole-host admission forbids any other active 3090 worker'
 assert own and len(host_workers)==3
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
 overlay=root/'candidate-source-overlay.tar';fetch(params['General/candidate_overlay_url'],overlay,OVERLAY_SHA,OVERLAY_BYTES)
 assert params['General/candidate_overlay_sha256']==OVERLAY_SHA
 seen=set()
 with tarfile.open(overlay) as package_overlay:
  for member in package_overlay:
   assert member.isfile() and member.name in OVERLAY_FILES and member.name not in seen and len(PurePosixPath(member.name).parts)==1
   data=package_overlay.extractfile(member).read();pin=OVERLAY_FILES[member.name]
   assert len(data)==pin['bytes'] and hashlib.sha256(data).hexdigest()==pin['sha256'];seen.add(member.name)
   # Preserve original transport/runtime package; only the declared verification entry changes.
   dest=stage/member.name
   if dest.exists():dest.rename(stage/('preserved-original-'+member.name))
   with dest.open('xb') as stream:stream.write(data)
 assert seen==set(OVERLAY_FILES)
 sys.path.insert(0,str(stage))
 from run_mixed_teacher_numeric import read_manifest
 manifest=stage/'candidate-input-manifest.json';data=read_manifest(manifest,MANIFEST_SHA)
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
  relay=ProgressRelay(log,sid)
  emit(phase='sequence_numeric_begin',sequence=sid,started_at=time.time(),log_path=str(log))
  with log.open('x') as stream:
   process=subprocess.Popen(commandline,stdout=stream,stderr=subprocess.STDOUT,env=os.environ.copy())
   emit(phase='sequence_process_started',sequence=sid,PID=process.pid,observed_at=time.time())
   while True:
    try:code=process.wait(timeout=60);relay.poll(final=True);break
    except subprocess.TimeoutExpired:
     relay.poll()
     try:
      p=psutil.Process(process.pid);cpu=p.cpu_times();emit(phase='sequence_independent_running',sequence=sid,wall_seconds=time.monotonic()-start,CPU_seconds=cpu.user+cpu.system,RSS_bytes=p.memory_info().rss,log_bytes=log.stat().st_size,last_log_write_epoch=log.stat().st_mtime)
     except psutil.NoSuchProcess:pass
  while relay.offset<log.stat().st_size:relay.poll(final=True)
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
 rows=sorted([r for r in data['rows'] if r['sequence_id']!='0087'],key=lambda r:r['sequence_id']);assert len(rows)==45;reports=[];errors=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(lane,rows[i::4]) for i in range(4)]
  for f in concurrent.futures.as_completed(futures):
   try:reports.extend(f.result())
   except BaseException:errors.append(traceback.format_exc())
 # Reconstruct partial success from sealed reports even when a lane later failed.
 reports=[{'sequence_id':f.parent.name,'path':f.parent.name+'/independent-targets.json','sha256':sha(f)} for f in sorted((root/'outputs').glob('*/independent-targets.json'))]
 write(root/'orchestration.json',{'errors':errors,'completed_report_count':len(reports),'automatic_retry':False,'cleanup':False});task.upload_artifact('orchestration',artifact_object=str(root/'orchestration.json'),wait_on_upload=True)
 assert not errors, errors
 assert len(reports)==45 and {r['sequence_id'] for r in reports}=={r['sequence_id'] for r in rows}
 index=root/'report-index.json';write(index,{'reports':sorted(reports,key=lambda r:r['sequence_id'])})
 source_contract=root/'candidate-source-execution-contract.json'
 write(source_contract,{'task_id':task.id,'input_manifest_sha256':MANIFEST_SHA,'candidate_overlay_SHA':OVERLAY_SHA,
 'expected_sequences':sorted(r['sequence_id'] for r in rows),'new_report_count':45,'reused_sequence':'0087',
 'reused_report_SHA':'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3',
 'reused_report_manifest_SHA':'22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9',
 'report_headers_rewritten':False,'source_aware_full46_join_still_required':True,'full46_accepted':False,
 'priority_training_admitted':False,'cleanup':False})
 for name,path in [('report-index',index),('candidate-source-execution-contract',source_contract)]:task.upload_artifact(name,artifact_object=str(path),wait_on_upload=True)
 task.close()
if __name__=='__main__':main()
