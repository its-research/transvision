"""Pending-authorization zero-event measurement diagnostic; no model or replay."""
import datetime, hashlib, json, subprocess, uuid
from pathlib import Path

root = Path(__file__).resolve().parent
request = json.loads((root/'GPU-measurement-entry-probe-request.json').read_text())
assert request['approval_pending'] is False and request.get('explicit_user_authorization')
source = (root/'rbf_gpu_replay_measurement_UUID_compatibility_candidate.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest() == request['source_sha256']
code = '''
import ast,hashlib,json,os,signal,subprocess,sys
from pathlib import Path
signal.alarm(120)
os.environ.update(CUDA_VISIBLE_DEVICES=REQUEST['GPU_uuid'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10).strip()
assert subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=10).strip()==REQUEST['GPU_uuid']
cgroup=None
for line in Path('/proc/self/cgroup').read_text().splitlines():
 if line.startswith('0::'):cgroup=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
assert cgroup is not None
assert (cgroup/'memory.max').read_text().strip()=='2147483648'
assert (cgroup/'memory.swap.max').read_text().strip()=='0'
assert (cgroup/'cpu.max').read_text().split()==['100000','100000']
assert os.sched_getaffinity(0)=={0}
sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cuda312-torch241/site')
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.get_num_threads()==1 and torch.get_num_interop_threads()==1
torch.cuda.set_per_process_memory_fraction(1073741824/torch.cuda.get_device_properties(0).total_memory)
assert hashlib.sha256(SOURCE.encode()).hexdigest()==REQUEST['source_sha256']
# Execute the complete SHA-bound measurement module in memory.
namespace={'__name__':'bounded_measurement_entry_probe'}
exec(compile(SOURCE,'hash-pinned-measurement-candidate','exec'),namespace)
import tempfile
with tempfile.TemporaryDirectory(prefix='rbf-measurement-entry-') as temporary:
 output=Path(temporary)/'measurement'
 calls=[]
 def empty_callback(**kwargs):
  calls.append(True)
  return {'completed_events':0}
 result=namespace['measure_replay'](empty_callback,device='cuda:0',output=output,expected_gpu_uuid=REQUEST['GPU_uuid'])
 evidence=json.loads((output/'GPU-runtime-measurement.json').read_text())
 assert calls==[True] and result['completed_events']==0 and evidence['sampler_finished'] and not evidence['sampler_errors']
 assert evidence['GPU_uuid']==REQUEST['GPU_uuid'] and evidence['replay_failure'] is None
 assert evidence['TF32_matmul'] is False and evidence['TF32_cudnn'] is False
 assert len(evidence['samples'])>=2 and evidence['completed_events']==0
 print(json.dumps(dict(measurement=evidence,source_sha256=REQUEST['source_sha256'],zero_event_probe=True,model_forward=False,forest_replay=False,cgroup_memory_peak_bytes=int((cgroup/'memory.peak').read_text()))))

'''.replace('REQUEST',repr(request)).replace('SOURCE',repr(source))
unit='rbf-measurement-entry-'+uuid.uuid4().hex[:12]
record=dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,request=request,automatic_retry=False)
path=root/(unit+'.json')
with path.open('x') as stream: json.dump(record,stream,indent=2)
command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','--property=RuntimeMaxSec=120','taskset','-c','0','python3','-']
try:
 result=subprocess.run(command,input=code,text=True,capture_output=True,timeout=150)
 record.update(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
except subprocess.TimeoutExpired as error:
 record.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(error))
path.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
raise SystemExit(record.get('exit_code',2))
