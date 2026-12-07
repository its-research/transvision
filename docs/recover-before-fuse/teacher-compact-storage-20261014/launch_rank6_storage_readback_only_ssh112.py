"""Independently decode already-collected bytes; no reference export/numerics.

The combined native/factor/teacher admission entry point retains all its gates.
This distinct job establishes storage fidelity only, with no GPU or network.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REMOTE = '/home/lbin/rbf-teacher-rank6-storage-readback-only-20261015'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
MANIFEST = 'a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
INVENTORY = '19be205293913ed3b7a84212f33cf9807d1fa4a669dac3f328806247b640d4c4'

RUNNER = r'''
import os,sys,json,time,signal,hashlib
from pathlib import Path
from verify_compact_teacher_collection import verify,read_pinned
p=json.load(sys.stdin);cg=Path('/sys/fs/cgroup')
assert sorted(os.sched_getaffinity(0))==[0]
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(Path('/dev').glob('nvidia*'))
for name,digest in p['sources'].items():
 assert hashlib.sha256((Path('/job')/name).read_bytes()).hexdigest()==digest
output=Path('/output');scratch=output/'scratch';scratch.mkdir(exist_ok=False)
def deadline(*args):raise TimeoutError('four-hour storage readback limit reached')
def progress(record):print(json.dumps(dict(record,observed_at=time.time())),flush=True)
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
try:
 inventory=read_pinned('/job/inventory.json',p['inventory_sha256'])
 result=verify('/collection/collected',manifest_sha256=p['manifest_sha256'],inventory=inventory,scratch_parent=scratch,max_scratch_bytes=8*1024**3,min_free_bytes=8*1024**3,progress=progress)
 assert result['members']==35 and len(result['databases'])==5
 assert result['scientific_acceptance'] is False and result['full_teacher_target_acceptance'] is False
 assert not list(scratch.iterdir())
 for name,digest in p['sources'].items():
  assert hashlib.sha256((Path('/job')/name).read_bytes()).hexdigest()==digest
 result.update(status='completed',finished_at=time.time(),scope='storage fidelity only; original-model factors, native semantic checks and full teacher numerics remain unaccepted',source_sha256=p['sources'])
 with (output/'independent-storage.json').open('x') as f:json.dump(result,f,indent=2)
 progress({'stage':'rank6_storage_readback_complete','witnesses':result['witnesses'],'scientific_acceptance':False})
except BaseException as error:
 with (output/'failure.json').open('x') as f:json.dump({'error_type':type(error).__name__,'error':str(error),'at':time.time(),'scientific_acceptance':False},f,indent=2)
 raise
'''

DEPLOY = r'''
import os,sys,json,time,shutil,hashlib,subprocess
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);collection=Path('/home/lbin/rbf-teacher-rank6-compact-20261015')
assert not root.exists() and not root.is_symlink()
assert not Path('/proc/922401').exists() and json.loads((collection/'terminal.json').read_bytes())['status']=='completed'
inventory_job=Path('/home/lbin/rbf-forest2027-archive-inventory-20261015')
assert not Path('/proc/936003').exists() and json.loads((inventory_job/'supervisor-terminal.json').read_bytes())['returncode']==0
assert hashlib.sha256((collection/'collected/compact-storage.json').read_bytes()).hexdigest()==p['manifest_sha256']
mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert mem['MemAvailable']>6*1024**3 and free>22*1024**3
assert 0 in os.sched_getaffinity(0) and os.getuid()==1000
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
assert root.name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
assert sum(len(x['text'].encode()) for x in p['files'].values())<1024**2
root.mkdir();(root/'output').mkdir()
for name,spec in p['files'].items():
 assert Path(name).name==name
 raw=spec['text'].encode();assert hashlib.sha256(raw).hexdigest()==spec['sha256']
 with (root/name).open('xb') as f:f.write(raw)
(root/'admission.json').write_text(json.dumps({'at':time.time(),'free_bytes':free,'MemAvailable':mem['MemAvailable'],'CPU_affinity':[0],'RAM_bytes':2*1024**3,'swap_bytes':0,'scratch_bytes':8*1024**3,'free_reserve_bytes':8*1024**3,'other_reserved_bytes':6*1024**3,'CUDA_disabled':True,'scientific_acceptance':False},indent=2))
pid=os.fork()
if pid:
 (root/'supervisor.json').write_text(json.dumps({'pid':pid}))
 print(json.dumps({'pid':pid,'root':str(root),'stage':'forked'}),flush=True);os._exit(0)
os.setsid();os.nice(10);os.sched_setaffinity(0,{0})
null=os.open('/dev/null',os.O_RDONLY);os.dup2(null,0);os.close(null)
fd=os.open(root/'supervisor.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
cmd=['docker','run','--rm','--pull=never','--name',root.name,'--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--cpus=1','--cpuset-cpus=0','--memory=2g','--memory-swap=2g','--pids-limit=64','--tmpfs=/tmp:rw,nosuid,nodev,size=64m','--workdir=/tmp','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1']
for src,dst,ro in [(root,'/job',True),(root/'output','/output',False),(collection,'/collection',True)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12','-i',p['image'],'-B','/job/runner.py']
with (root/'progress.log').open('xb') as log:
 done=subprocess.run(cmd,input=json.dumps({'sources':p['sources'],'inventory_sha256':p['inventory_sha256'],'manifest_sha256':p['manifest_sha256']}).encode(),stdout=log,stderr=subprocess.STDOUT)
(root/'supervisor-terminal.json').write_text(json.dumps({'returncode':done.returncode,'finished_at':time.time(),'scientific_acceptance':False},indent=2))
os._exit(0)
'''


def main():
    out = HERE/'rank6-storage-readback-only-launch-20261015.json'
    if out.exists():raise FileExistsError('prior launch preserved; inspect its process')
    files = {'runner.py':RUNNER,'inventory.json':(HERE/'rank6-original-member-inventory.json').read_text()}
    assert hashlib.sha256(files['inventory.json'].encode()).hexdigest()==INVENTORY
    for name in ('compact_teacher_reader.py','verify_compact_teacher_collection.py'):
        files[name]=(REPO/'tools/event_track_v2x'/name).read_text()
    sources={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    p={'root':REMOTE,'image':IMAGE,'manifest_sha256':MANIFEST,'inventory_sha256':INVENTORY,'sources':sources,
       'files':{k:{'text':v,'sha256':sources[k]} for k,v in files.items()}}
    done=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],input=json.dumps(p),text=True,capture_output=True,timeout=30)
    result={'returncode':done.returncode,'stdout':done.stdout,'stderr':done.stderr,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'sources':sources,'remote_root':REMOTE,'scientific_acceptance':False,'scope':'storage readback only; no model reference transport or numerical target acceptance'}
    with out.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
    if done.returncode:raise SystemExit(done.returncode)


if __name__=='__main__':main()
