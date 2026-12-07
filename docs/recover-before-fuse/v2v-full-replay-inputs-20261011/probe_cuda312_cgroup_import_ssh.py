"""Approval-gated import diagnostic; no CUDA device calls or replay."""
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

ROOT = Path(__file__).resolve().parent
candidate = json.loads((ROOT / 'CUDA312-cgroup-import-diagnostic-candidate.json').read_bytes())
assert candidate['approval_pending'] is False and candidate.get('explicit_user_authority')
assert candidate['memory_max_bytes'] == 2147483648 and candidate['memory_swap_max_bytes'] == 0
SCRIPT = r'''
import os,sys,json,resource,signal,datetime,traceback
from pathlib import Path
signal.alarm(60)
os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
rel=Path('/proc/self/cgroup').read_text().strip().split('::',1)[1]
group=Path('/sys/fs/cgroup')/rel.lstrip('/')
limits={name:(group/name).read_text().strip() for name in ['memory.max','memory.swap.max','cpu.max']}
assert limits=={'memory.max':'2147483648','memory.swap.max':'0','cpu.max':'100000 100000'}
assert sorted(os.sched_getaffinity(0))==[0]
assert resource.getrlimit(resource.RLIMIT_AS)==(resource.RLIM_INFINITY,resource.RLIM_INFINITY)
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),cgroup=rel,limits=limits,CPU_affinity=[0],CUDA_disabled=True,import_passed=False,GPU_runtime_qualified=False,replay_executed=False)
try:
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cuda312-torch241/site')
 import torch,numpy,scipy
 assert torch.__version__.split('+')[0]=='2.4.1' and torch.version.cuda=='12.1'
 assert numpy.__version__=='1.26.4' and scipy.__version__=='1.14.1'
 assert torch.cuda.is_initialized() is False
 result.update(import_passed=True,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=numpy.__version__,scipy=scipy.__version__,GPU_initialized=False)
except BaseException as exc:
 result.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
result['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(result),flush=True)
sys.exit(0 if result['import_passed'] else 1)
'''
unit = 'rbf-cuda312-import-' + uuid.uuid4().hex[:12]
command = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
 'systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,
 '--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%',
 'taskset','-c','0','python3','-']
proc = subprocess.run(command,input=SCRIPT,text=True,capture_output=True,timeout=120)
record = dict(exit_code=proc.returncode,unit=unit,script_sha256=hashlib.sha256(SCRIPT.encode()).hexdigest(),
 candidate_sha256=hashlib.sha256((ROOT/'CUDA312-cgroup-import-diagnostic-candidate.json').read_bytes()).hexdigest(),
 stdout=proc.stdout,stderr=proc.stderr,automatic_retry=False)
output=ROOT/('CUDA312-cgroup-import-'+unit+'.json')
with output.open('x') as stream:json.dump(record,stream,indent=2)
print(json.dumps(record))
raise SystemExit(proc.returncode)
