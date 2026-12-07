"""One-shot read-only inventory; 1 CPU, 2 GiB address space, CUDA off, 1h wall."""
import json, subprocess, argparse
parser=argparse.ArgumentParser()
parser.add_argument("--rank",type=int,choices=range(8),required=True)
args=parser.parse_args()
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
from urllib.parse import urlsplit
p=Path(__file__).resolve().parent
out=p/f'rank{args.rank}-live-inventory.json'
if out.exists(): raise FileExistsError('prior inventory preserved')
t=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
if str(t.status)!='completed': raise ValueError('producer not completed')
a=t.artifacts[f'replay-rank{args.rank}']
u=urlsplit(a.url)
if u.scheme!='http' or u.netloc!='10.100.34.118:8081': raise ValueError('unexpected origin')
remote=r'''
import os,sys,json,resource,signal,urllib.request,types
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
signal.alarm(3600)
p=json.load(sys.stdin)
m=types.ModuleType('stream_archive');exec(p['stream_source'],m.__dict__);sys.modules['stream_archive']=m
scope={};exec(p['inventory_source'],scope)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**kw): return None
req=urllib.request.Request(p['url'],headers={'Authorization':'Bearer '+p['token'],'Accept-Encoding':'identity'})
print(json.dumps({'stage':'inventory_start','affinity':sorted(os.sched_getaffinity(0)),'address_space_limit':resource.getrlimit(resource.RLIMIT_AS),'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],'archive_bytes':p['bytes']}),flush=True)
with urllib.request.build_opener(NoRedirect).open(req,timeout=120) as response:
 if response.status!=200 or response.headers.get('Content-Encoding','identity')!='identity': raise ValueError('response identity mismatch')
 result=scope['inventory_verified'](response,expected_bytes=p['bytes'],expected_sha256=p['sha256'],max_members=10000)
print(json.dumps({'stage':'inventory_complete','result':result}),flush=True)
'''
payload={'url':a.url,'bytes':a.size,'sha256':a.hash,'token':Session().token,
 'stream_source':(p/'stream_archive.py').read_text(),'inventory_source':(p/'inventory_archive.py').read_text()}
import shlex
proc=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
try:
 stdout,stderr=proc.communicate(json.dumps(payload),timeout=3630)
except subprocess.TimeoutExpired:
 proc.kill();stdout,stderr=proc.communicate()
record={'task_id':t.id,'artifact':f'replay-rank{args.rank}','returncode':proc.returncode,'stdout':stdout,'stderr':stderr,'scientific_acceptance':False}
# Never write credentials into output, even if an unexpected exception echoed input.
record['stdout']=record['stdout'].replace(payload['token'],'[REDACTED]')
record['stderr']=record['stderr'].replace(payload['token'],'[REDACTED]')
with out.open('x') as f: json.dump(record,f,indent=2)
print(json.dumps({'record':str(out),'returncode':proc.returncode}),flush=True)
