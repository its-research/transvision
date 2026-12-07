"""Linux runtime metadata only; no numerical pair, no model, no Mac hashing."""
from pathlib import Path
import json,subprocess,shlex
D=Path(__file__).absolute().parent
probe=r'''
import sys,json,os,ctypes,hashlib,importlib.metadata,datetime
from pathlib import Path
import numpy, scipy.linalg
assert sys.platform=='linux'
paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'openblas' in line.lower() and line.split()[-1].startswith('/')})
assert len(paths)==2,paths
records=[]
for path in paths:
 lib=ctypes.CDLL(path,mode=os.RTLD_NOLOAD)
 interfaces=[]
 for name in ['openblas_get_num_threads64_','openblas_get_num_threads','scipy_openblas_get_num_threads']:
  try:fn=getattr(lib,name)
  except AttributeError:continue
  fn.argtypes=[];fn.restype=ctypes.c_int;interfaces.append({'getter':name,'configured_threads':fn()})
 assert interfaces
 h=hashlib.sha256()
 with open(path,'rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 records.append({'path':path,'bytes':Path(path).stat().st_size,'SHA256':h.hexdigest(),'interfaces':interfaces,'RTLD_NOLOAD':True})
keys=['OPENBLAS_NUM_THREADS','OPENBLAS_DEFAULT_NUM_THREADS','GOTO_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_THREAD_TIMEOUT','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'Python':sys.version,'NumPy':importlib.metadata.version('numpy'),'SciPy':importlib.metadata.version('scipy'),'loaded_BLAS_libraries':records,'selected_inherited_environment':{k:os.environ.get(k) for k in keys},'numeric_oracle_or_model_executed':False,'actual_thread_limits_changed':False,'idle0087_pair_slot_consumed':False}))
'''
remote=r'''
from pathlib import Path
import json,sys,subprocess,shutil,datetime,hashlib
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-idle0087-Linux-preparation-20261102-metadata-parser-fix');assert not root.exists()
active=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines();assert not active,'Preserve existing work'
mem=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
assert mem>8*1024**3 and shutil.disk_usage(root.parent).free>2*1024**3
root.mkdir();(root/'runtime_probe.py').write_text(p['probe']);image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
cmd=['docker','run','--name','rbf-idle0087-Linux-BLAS-metadata-20261102-parser-fix','--read-only','--network=none','--gpus','all','--mount','type=bind,src='+str(root)+',dst=/prepare,readonly','--entrypoint=/usr/bin/python3.12',image,'-B','/prepare/runtime_probe.py']
(root/'runtime_probe_start.json').write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'command':cmd,'MemAvailable':mem,'disk_free_bytes':shutil.disk_usage(root).free,'existing_containers':active,'no_new_resource_caps':True,'numeric_or_pair_execution':False},indent=2)+'\n')
r=subprocess.run(cmd,text=True,capture_output=True);result={'exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'probe_SHA256':hashlib.sha256(p['probe'].encode()).hexdigest(),'actual_numeric_pair_execution':False};(root/'runtime_probe_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps({'probe':probe}),text=True,capture_output=True,timeout=60)
with (D/'idle0087-Linux-BLAS-metadata-parser-fix-execution-20261102.json').open('x') as f:json.dump({'SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
x=json.loads(r.stdout)
with (D/'idle0087-Linux-BLAS-metadata-parser-fix-result-20261102.json').open('x') as f:json.dump(x,f,indent=2)
if x['exit']:raise SystemExit(x['stderr'])
print(x['stdout'])
