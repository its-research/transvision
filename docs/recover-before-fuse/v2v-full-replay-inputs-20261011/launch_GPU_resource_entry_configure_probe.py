"""Explicitly authorized configure-only diagnostic; no model or replay."""
import datetime, hashlib, json, subprocess, uuid
from pathlib import Path

root = Path(__file__).resolve().parent
request = json.loads((root/'GPU-resource-entry-configure-probe-request.json').read_text())
assert request['approval_pending'] is False and request.get('explicit_user_authorization')
source = (root/'paper_gpu_resources_UUID_compatibility_candidate.py').read_text()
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
torch.cuda.set_per_process_memory_fraction(1073741824/torch.cuda.get_device_properties(0).total_memory)
assert hashlib.sha256(SOURCE.encode()).hexdigest()==REQUEST['source_sha256']
# Execute the exact candidate configure functions, without executing replay
# measurement code or substituting fake Torch properties.
names={'validate_contract','physical_gpu_uuid','configure'}
tree=ast.parse(SOURCE);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(nodes)==3
namespace={'os':os,'re':__import__('re'),'KIND':'rbf_single_GPU_resource_runtime_v1'}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'hash-pinned-configure-candidate','exec'),namespace)
hardware=namespace['configure'](REQUEST['contract'])
assert hardware['GPU_uuid']==REQUEST['GPU_uuid'] and hardware['TF32_matmul'] is False and hardware['TF32_cudnn'] is False
print(json.dumps(dict(hardware=hardware,source_sha256=REQUEST['source_sha256'],configure_only=True,full_module_dependency_qualification=False,model_forward=False,forest_replay=False,cgroup_memory_peak_bytes=int((cgroup/'memory.peak').read_text()))))
'''.replace('REQUEST',repr(request)).replace('SOURCE',repr(source))
unit='rbf-resource-entry-configure-'+uuid.uuid4().hex[:12]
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
