"""Collect one completed registered teacher rank within a fixed CPU/disk contract.

Credentials travel over SSH stdin and remain in memory. Originals are preserved.
The remote PID and terminal result distinguish a running collector from readiness.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REMOTE = '/home/lbin/rbf-teacher-rank6-compact-20261015'
FILES = [
    'tools/event_track_v2x/stream_compact_teacher_archive.py',
    'tools/event_track_v2x/compact_teacher_database.py',
    'transvision/models/event_track_v2x/compact_witness_storage.py',
]
REMOTE_CODE = r'''
import os,sys,json,hashlib,resource,signal,shutil,time,traceback,urllib.request
from pathlib import Path
p=json.load(sys.stdin)
root=Path(p['root'])
if root.exists() or root.is_symlink():raise ValueError('prior run preserved; no duplicate launch')
if shutil.disk_usage(root.parent).free < p['limits']['max_live_bytes']+p['limits']['min_free_bytes']:
 raise ValueError('insufficient free capacity for declared contract')
root.mkdir()
for name,spec in p['files'].items():
 data=spec['source'].encode()
 if hashlib.sha256(data).hexdigest()!=spec['sha256']:raise ValueError('transport SHA differs')
 target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
(root/'contract.json').write_text(json.dumps({k:p[k] for k in ['task','artifact','bytes','sha256','limits']} ,indent=2))
pid=os.fork()
if pid:
 print(json.dumps({'pid':pid,'root':str(root),'stage':'collector_forked'}),flush=True)
 os._exit(0)
os.setsid()
fd=os.open(root/'progress.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
null=os.open('/dev/null',os.O_RDONLY);os.dup2(null,0);os.close(null)
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NVIDIA_VISIBLE_DEVICES']='void'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
os.nice(10)
def deadline(signum,frame):raise TimeoutError('declared four-hour wall limit reached; partial preserved')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
def progress(r):
 r=dict(r,observed_at=time.time());print(json.dumps(r),flush=True)
result={'scientific_acceptance':False}
try:
 sys.path.insert(0,str(root/'tools/event_track_v2x'))
 from stream_compact_teacher_archive import collect
 progress({'stage':'collector_started','pid':os.getpid(),'affinity':sorted(os.sched_getaffinity(0)),
  'address_space_limit':resource.getrlimit(resource.RLIMIT_AS),'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],
  'archive_bytes':p['bytes'],'limits':p['limits']})
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kwargs):return None
 req=urllib.request.Request(p['url'],headers={'Authorization':'Bearer '+p['token'],'Accept-Encoding':'identity'})
 with urllib.request.build_opener(NoRedirect).open(req,timeout=120) as response:
  if response.status!=200 or response.headers.get('Content-Encoding','identity')!='identity':
   raise ValueError('unexpected registered HTTP representation')
  proof=collect(response,root/'collected',expected_bytes=p['bytes'],expected_sha256=p['sha256'],
   progress=progress,**p['limits'])
 result.update(status='completed',stored_bytes=proof['stored_bytes'],members=len(proof['files']))
except BaseException as e:
 result.update(status='failed',error_type=type(e).__name__,error=str(e).replace(p['token'],'[REDACTED]'))
finally:
 result['finished_at']=time.time()
 (root/'terminal.json').write_text(json.dumps(result,indent=2))
 progress(result)
os._exit(0 if result['status']=='completed' else 1)
'''

def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    if str(task.status) != 'completed':
        raise ValueError('completed producer required')
    artifact = task.artifacts['replay-rank6']
    url = urlsplit(artifact.url)
    if url.scheme != 'http' or url.netloc != '10.100.34.118:8081' or url.username or url.password:
        raise ValueError('registered origin differs')
    if artifact.size != 34284235654 or artifact.hash != '129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb':
        raise ValueError('previous full-byte inventory binding differs')
    files = {}
    for name in FILES:
        data = (ROOT/name).read_bytes()
        files[name] = {'source':data.decode(), 'sha256':hashlib.sha256(data).hexdigest()}
    payload = {'root':REMOTE,'task':task.id,'artifact':'replay-rank6','url':artifact.url,
               'token':Session().token,'bytes':artifact.size,'sha256':artifact.hash,'files':files,
               'limits':{'max_live_bytes':48*1024**3,'max_database_bytes':16*1024**3,
                         'max_compact_bytes':8*1024**3,'min_free_bytes':8*1024**3}}
    out = Path(__file__).with_name('rank6-collection-launch.json')
    if out.exists():
        raise FileExistsError('launch receipt exists; inspect existing PID instead')
    proc = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                           'lbin@10.100.35.112','python3 -u -c '+shlex.quote(REMOTE_CODE)],
                          input=json.dumps(payload),text=True,capture_output=True,timeout=30)
    record = {'task':task.id,'artifact':'replay-rank6','remote_root':REMOTE,
              'limits':payload['limits'],'files':{k:v['sha256'] for k,v in files.items()},
              'returncode':proc.returncode,'stdout':proc.stdout.replace(payload['token'],'[REDACTED]'),
              'stderr':proc.stderr.replace(payload['token'],'[REDACTED]'),'scientific_acceptance':False}
    with out.open('x') as f:
        json.dump(record,f,indent=2)
    print(json.dumps(record),flush=True)
    if proc.returncode:
        raise SystemExit(proc.returncode)

if __name__ == '__main__':
    main()
