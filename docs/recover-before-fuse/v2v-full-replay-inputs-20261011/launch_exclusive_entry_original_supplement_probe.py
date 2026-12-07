"""Approval-gated isolated CPU dependency check; never starts replay."""
import ast, datetime, hashlib, json, subprocess, uuid
from pathlib import Path
root=Path(__file__).resolve().parent
request=json.loads((root/'exclusive-entry-original-source-probe-request.json').read_text())
assert request['approval_pending'] is False and request.get('explicit_user_authorization')
manifest=json.loads((root/'import-probe-package.json').read_text())
supplement=json.loads((root/'exclusive-entry-original-source-supplement.json').read_text())
contents={}
for member in supplement['members']:
 p=Path('/Users/lbin/transvision')/member['path'];b=p.read_bytes()
 assert hashlib.sha256(b).hexdigest()==member['sha256'];contents[member['path']]=b.decode()
unit='rbf-exclusive-entry-'+uuid.uuid4().hex[:12]
code='MANIFEST='+repr(manifest)+'\nSUPPLEMENT='+repr(supplement)+'\nCONTENTS='+repr(contents)+'\nUNIT='+repr(unit)+'\n'+r'''
import hashlib,json,os,shutil,signal,sys
from pathlib import Path
signal.alarm(120)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
assert os.sched_getaffinity(0)=={0}
cgroup=next(Path('/sys/fs/cgroup')/line[3:].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
assert (cgroup/'memory.max').read_text().strip()=='2147483648'
assert (cgroup/'memory.swap.max').read_text().strip()=='0'
assert (cgroup/'cpu.max').read_text().split()==['100000','100000']
base=Path('/home/lbin/rbf-independent-native-20261011');old=base/'import-probe-dbaf7325';new=base/UNIT
assert not new.exists()
for m in MANIFEST['files']:assert hashlib.sha256((old/m['path']).read_bytes()).hexdigest()==m['sha256']
new.mkdir()
for m in MANIFEST['files']:
 dst=new/m['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old/m['path'],dst)
for m in SUPPLEMENT['members']:
 dst=new/m['path'];assert not dst.exists();dst.write_text(CONTENTS[m['path']]);assert hashlib.sha256(dst.read_bytes()).hexdigest()==m['sha256']
sys.path[:0]=[str(new),str(base/'cpu312-torch241/site')]
from transvision.models.event_track_v2x.exclusive_paper_runtime import default_configuration
from transvision.models.event_track_v2x.paper_runtime_selection import runtime,allocation_configuration
c=default_configuration(allocation='bound');r=runtime(c);a=allocation_configuration(c)
assert r.__name__.endswith('.exclusive_paper_runtime') and type(a).__name__=='PersistentExclusiveCompletionConfig'
for m in MANIFEST['files']:
 assert hashlib.sha256((old/m['path']).read_bytes()).hexdigest()==m['sha256']
 assert hashlib.sha256((new/m['path']).read_bytes()).hexdigest()==m['sha256']
print(json.dumps({'isolated_root':str(new),'original_preserved':True,'backend':c['backend'],'configuration_type':type(a).__name__,'original_members_verified':len(MANIFEST['files']),'CUDA_enabled':False,'model_forward':False,'forest_replay':False}))
'''
record={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'request':request,'automatic_retry':False};p=root/(unit+'.json')
with p.open('x') as f:json.dump(record,f,indent=2)
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','systemd-run','--user','--wait','--pipe','--collect','--unit='+unit,'--property=MemoryMax=2147483648','--property=MemorySwapMax=0','--property=CPUQuota=100%','--property=RuntimeMaxSec=120','taskset','-c','0','python3','-']
try:
 r=subprocess.run(cmd,input=code,text=True,capture_output=True,timeout=150);record.update(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
except subprocess.TimeoutExpired as e:record.update(observation_timed_out=True,remote_terminal_state_unproven=True,error=str(e))
p.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record));raise SystemExit(record.get('exit_code',2))
