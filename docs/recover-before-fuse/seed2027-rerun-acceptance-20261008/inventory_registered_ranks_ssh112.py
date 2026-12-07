"""Read-only registered archive inventory, without persistent archive storage.

Eight completed forest archives only. No model-reference export or replay.
Credentials go through encrypted SSH stdin and Docker stdin, never to disk.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = '/home/lbin/rbf-forest2027-archive-inventory-20261015'
NAME = 'rbf-forest2027-archive-inventory-20261015'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'

JOB = r'''
import os,sys,json,time,signal,hashlib,urllib.request
from pathlib import Path
from urllib.parse import urlsplit
sys.path.insert(0,'/job')
from inventory_archive import inventory_verified
p=json.load(sys.stdin)
cg=Path('/sys/fs/cgroup')
assert sorted(os.sched_getaffinity(0))==[0]
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not list(Path('/dev').glob('nvidia*'))
def deadline(*args):raise TimeoutError('four-hour inventory wall limit reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
results=[]
for artifact in p['artifacts']:
 u=urlsplit(artifact['url'])
 assert u.scheme=='http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081') and not u.username and not u.password
 print(json.dumps({'stage':'rank_inventory_begin','rank':artifact['rank'],'at':time.time()}),flush=True)
 request=urllib.request.Request(artifact['url'],headers={'Authorization':'Bearer '+p['token'],'Accept-Encoding':'identity'})
 with urllib.request.build_opener(NoRedirect).open(request,timeout=120) as response:
  assert response.status==200 and response.headers.get('Content-Encoding','identity')=='identity'
  result=inventory_verified(response,expected_bytes=artifact['bytes'],expected_sha256=artifact['sha256'],max_members=1000,max_unpacked_bytes=16*1024**3)
 result['rank']=artifact['rank'];results.append(result)
 print(json.dumps({'stage':'rank_inventory_verified','rank':artifact['rank'],'unpacked_bytes':result['unpacked_file_bytes'],'files':len(result['files']),'at':time.time()}),flush=True)
assert sorted(x['rank'] for x in results)==list(range(8))
result={'task_id':p['task_id'],'status':'completed','ranks':results,'extracted_bytes':0,'scientific_acceptance':False,'full_forest_accepted':False,'finished_at':time.time()}
data=json.dumps(result,indent=2).encode();assert len(data)<1024**2
with Path('/output/inventory.json').open('xb') as f:f.write(data)
print(json.dumps({'stage':'all_rank_inventories_complete','at':time.time(),'scientific_acceptance':False}),flush=True)
'''

SUPERVISOR = r'''
import os,sys,json,time,hashlib,shutil,subprocess
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);name=p['name']
assert not root.exists() and not root.is_symlink()
assert 0 in os.sched_getaffinity(0)
assert shutil.disk_usage(root.parent).free>18*1024**3
mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>6*1024**3
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
root.mkdir();(root/'output').mkdir()
for name,spec in p['files'].items():
 assert Path(name).name==name
 data=spec['text'].encode();assert hashlib.sha256(data).hexdigest()==spec['sha256']
 with (root/name).open('xb') as f:f.write(data)
(root/'admission.json').write_text(json.dumps({'checked_at':time.time(),'free_bytes':shutil.disk_usage(root).free,'MemAvailable':mem['MemAvailable'],'CPU_affinity':[0],'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'max_output_bytes':1024**2,'max_unpacked_bytes_per_rank':16*1024**3,'persistent_archive_bytes':0,'scientific_acceptance':False},indent=2))
pid=os.fork()
if pid:
 (root/'supervisor.json').write_text(json.dumps({'pid':pid}))
 print(json.dumps({'pid':pid,'root':str(root),'stage':'forked'}),flush=True);os._exit(0)
os.setsid();os.nice(10);os.sched_setaffinity(0,{0})
fd=os.open(root/'supervisor.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
null=os.open('/dev/null',os.O_RDONLY);os.dup2(null,0);os.close(null)
cmd=['docker','run','--rm','--pull=never','--name',p['name'],'--network=host','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--cpus=1','--cpuset-cpus=0','--memory=2g','--memory-swap=2g','--pids-limit=64','--tmpfs=/tmp:rw,nosuid,nodev,size=64m','--workdir=/tmp','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,src='+str(root)+',dst=/job,readonly','--mount','type=bind,src='+str(root/'output')+',dst=/output','--entrypoint=/usr/bin/python3.12','-i',p['image'],'-B','/job/job.py']
try:
 with (root/'progress.log').open('xb') as log:
  done=subprocess.run(cmd,input=json.dumps(p['request']).encode(),stdout=log,stderr=subprocess.STDOUT,timeout=14520)
 result={'returncode':done.returncode,'finished_at':time.time(),'scientific_acceptance':False}
except BaseException as error:
 result={'status':'supervisor_error','error_type':type(error).__name__,'finished_at':time.time(),'scientific_acceptance':False}
(root/'supervisor-terminal.json').write_text(json.dumps(result,indent=2))
os._exit(0)
'''


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    binding = json.loads((HERE/'live-producer-identity-admission-20261015.json').read_bytes())
    task = Task.get_task(task_id=binding['task_id'])
    assert str(task.status) == 'completed'
    assert task.get_parameters()['General/recipe_sha256'] == binding['recipe_sha256']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == binding['bootstrap_sha256']
    assert hashlib.sha256(json.dumps(task.get_base_docker(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest() == binding['container_identity_sha256']
    artifacts = []
    for rank in range(8):
        artifact = task.artifacts['replay-rank'+str(rank)]
        expected = binding['registered_artifacts']['replay-rank'+str(rank)]
        assert artifact.hash == expected['sha256'] and artifact.size == expected['bytes']
        artifacts.append(dict(rank=rank, url=artifact.url, **expected))
    files = {'job.py': JOB}
    directory = HERE.parent/'teacher-storage-candidate-20261014'
    for name in ('inventory_archive.py','stream_archive.py'):
        files[name] = (directory/name).read_text()
    payload = {'root': REMOTE, 'name': NAME, 'image': IMAGE,
               'files': {k:{'text':v,'sha256':hashlib.sha256(v.encode()).hexdigest()} for k,v in files.items()},
               'request': {'task_id':task.id,'artifacts':artifacts,'token':Session().token}}
    out = HERE/'archive-inventory-launch-20261015.json'
    if out.exists():
        raise FileExistsError('prior inventory launch preserved; inspect its handle')
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(SUPERVISOR)],
        input=json.dumps(payload),text=True,capture_output=True,timeout=30)
    token=payload['request']['token']
    record={'returncode':result.returncode,'stdout':result.stdout.replace(token,'[REDACTED]'),'stderr':result.stderr.replace(token,'[REDACTED]'),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'remote_root':REMOTE,'task_id':task.id,'scientific_acceptance':False}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    if result.returncode:raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
