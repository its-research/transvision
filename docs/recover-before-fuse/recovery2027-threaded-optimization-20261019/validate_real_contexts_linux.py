"""Single authorized, bounded Linux synthetic parity validation on SSH112."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parent
source = root.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
files = {n:(root/n).read_bytes() for n in ['validate_real_contexts.py','real2027-plan.json','real2027-inputs/sequence0002-events.json','real2027-inputs/sequence0002-frozen-logits.json']}
remote = r'''
import json,base64,hashlib,pathlib,subprocess,os,shutil,datetime
p=json.load(__import__('sys').stdin)
r=pathlib.Path('/home/lbin/rbf-recovery2027-context-binding-20261019')
assert not r.exists()
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert shutil.disk_usage('/home/lbin').free>8*1024**3
mem=dict(x.split(':',1) for x in pathlib.Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>8*1024**3
r.mkdir();(r/'output').mkdir()
for name,v in p['files'].items():
 rel=pathlib.Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 b=base64.b64decode(v['data'],validate=True);assert hashlib.sha256(b).hexdigest()==v['sha256']
 f=r/rel;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
job="""
import pathlib,subprocess,os,json,shutil
c=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={0}
assert int((c/'memory.max').read_text())==2147483648
assert int((c/'memory.swap.max').read_text())==0
quota,period=map(int,(c/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']==''
subprocess.run(['python3','/job/validate_real_contexts.py'],check=True,timeout=600)
"""
cmd=['docker','run','--name',r.name,'--pull=never','--user',f'{os.getuid()}:{os.getgid()}',
 '--cpuset-cpus','0','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/output',
 '--mount',f'type=bind,src={r},dst=/job,readonly','--mount',f'type=bind,src={r}/output,dst=/output',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-threaded-runtime-20261019/runtime,dst=/runtime,readonly','--mount','type=bind,src=/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019/output/bundle,dst=/inputs,readonly','--mount','type=bind,src=/home/lbin/rbf-recovery2027-raw-binding-20261019/output,dst=/raw,readonly','--entrypoint','python3','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-c',job]
try:
 run=subprocess.run(cmd,capture_output=True,text=True,timeout=660)
 result={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
except subprocess.TimeoutExpired:
 subprocess.run(['docker','stop','--time','5',r.name],capture_output=True)
 result={'returncode':124,'error':'bounded validation timeout'}
result['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
f=r/'output/context-validation.json'
if f.exists():result['validation']=json.loads(f.read_text());result['result_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
(r/'terminal.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''
payload={'files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=690)
out={'ssh_returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'input_pins':{n:v['sha256'] for n,v in payload['files'].items()}}
(root/'real2027-context-readback.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
