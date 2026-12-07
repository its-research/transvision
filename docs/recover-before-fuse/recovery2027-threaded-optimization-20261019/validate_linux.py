"""Single authorized, bounded Linux synthetic parity validation on SSH112."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parent
source = root.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
files = {n:(root/n).read_bytes() for n in ['restricted_children.cpp','threaded_factors.py','validate_candidate.py']}
files.update({'frozen/'+n:(source/n).read_bytes() for n in ['identity_forest.py','recovery_off_tracking.py','paper_decision.py']})
remote = r'''
import json,base64,hashlib,pathlib,subprocess,os,shutil,datetime
p=json.load(__import__('sys').stdin)
r=pathlib.Path('/home/lbin/rbf-recovery2027-threaded-validation-20261019')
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
for name in ['threaded_factors.py','validate_candidate.py']:shutil.copyfile('/job/'+name,'/output/'+name)
subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','/job/restricted_children.cpp','-o','/output/native.so'],check=True,timeout=30)
shutil.copyfile('/job/restricted_children.cpp','/output/restricted_children.cpp')
subprocess.run(['python3','/output/validate_candidate.py','/output/native.so','/job/frozen'],check=True,timeout=180)
p=pathlib.Path('/output/local-validation.json');v=json.loads(p.read_text());v['Linux_runtime_qualified']=True;v['qualification_scope']='Linux synthetic parity only, real-event qualification pending';v['resource_contract']={'CPU':1,'threads_tested':[1,2,4],'RAM_bytes':2147483648,'swap_bytes':0,'CUDA_disabled':True,'network':'none','memory_peak':int((c/'memory.peak').read_text())};p.write_text(json.dumps(v,indent=2))
"""
cmd=['docker','run','--name',r.name,'--pull=never','--user',f'{os.getuid()}:{os.getgid()}',
 '--cpuset-cpus','0','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/output',
 '--mount',f'type=bind,src={r},dst=/job,readonly','--mount',f'type=bind,src={r}/output,dst=/output',
 '--entrypoint','python3','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-c',job]
try:
 run=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
 result={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
except subprocess.TimeoutExpired:
 subprocess.run(['docker','stop','--time','5',r.name],capture_output=True)
 result={'returncode':124,'error':'bounded validation timeout'}
result['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
f=r/'output/local-validation.json'
if f.exists():result['validation']=json.loads(f.read_text());result['result_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
(r/'terminal.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''
payload={'files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=270)
out={'ssh_returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'input_pins':{n:v['sha256'] for n,v in payload['files'].items()}}
(root/'linux-validation-readback.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
