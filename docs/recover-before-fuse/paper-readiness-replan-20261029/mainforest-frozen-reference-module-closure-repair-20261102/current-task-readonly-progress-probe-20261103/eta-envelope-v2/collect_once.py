"""Collect only registered exact-task diagnostic report; all SHA runs on112."""
from pathlib import Path
import base64,datetime,json,shlex,subprocess
from urllib.parse import urlsplit
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
TARGET='abaf7070a8ac4a5597dfedf88f7c8806';SOURCE_SHA='9a2d7f57b2f4cfc0a9b773a90cd49093bc6fd9f42f607932a1df4c59d281ba97'
GROUPS={'10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7'}
REMOTE=r'''
from pathlib import Path
import base64,datetime,hashlib,json,sys,urllib.request
p=json.load(sys.stdin);assert hashlib.sha256(base64.b64decode(p['source'],validate=True)).hexdigest()==p['source_sha256']=='9a2d7f57b2f4cfc0a9b773a90cd49093bc6fd9f42f607932a1df4c59d281ba97'
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
root=Path('/home/lbin/rbf-owned-mainforest-progress-probe-preparation-20261103/eta-envelope-v2/terminal-readback');root.mkdir(exist_ok=False)
with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(p['url'],headers=p['headers']),timeout=90) as response:
 assert response.status==200;b=response.read(p['bytes']+1)
assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256']
v=json.loads(b);assert v['target']=='abaf7070a8ac4a5597dfedf88f7c8806' and v['target_source_SHA256']=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
for key in ['GPU_or_PID_or_memory_or_environment_or_database_or_model_access','signals_or_task_mutation','automatic_retry','scientific_acceptance']:assert v[key] is False
assert isinstance(v['observations'],list) and 0<=len(v['observations'])<=2
if p['status']=='completed':assert len(v['observations'])==2 and 'failure' not in v
(root/'readonly-progress.json').write_bytes(b)
print(json.dumps(dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),remote_path=str(root/'readonly-progress.json'),diagnostic_only=True,numerical_acceptance=False)))
'''
def main():
 attempt=json.loads((H/'attempt.json').read_bytes());t=Task.get_task(task_id=attempt['task_id']);t.reload();status=str(t.status)
 if status not in ['completed','failed','stopped']:print(json.dumps(dict(held=True,status=status,collection_not_started=True)));return
 assert t.data.last_worker in GROUPS and t.get_parameters()['General/target_task']==TARGET
 assert t.data.script.diff==(H/'probe.py').read_text()
 out=H/'terminal-readback';out.mkdir(exist_ok=False)
 with (out/'platform-terminal.json').open('x') as f:json.dump(dict(task_id=t.id,status=status,worker=t.data.last_worker,started_UTC=str(t.data.started),completed_UTC=str(t.data.completed),artifact_names=list(t.artifacts),automatic_retry=False),f,indent=2)
 assert 'readonly-target-progress' in t.artifacts,'preserve platform terminal; missing report is not progress proof'
 a=t.artifacts['readonly-target-progress'];u=urlsplit(a.url);assert u.scheme=='http' and u.netloc=='10.100.34.118:8081' and t.id in u.path and 0<a.size<=512*1024
 payload=dict(source=base64.b64encode(t.data.script.diff.encode()).decode(),source_sha256=SOURCE_SHA,url=a.url,bytes=a.size,sha256=a.hash,task_id=t.id,status=status,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}))
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=120)
 with (out/'remote-collection-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
 assert r.returncode==0,r.stderr
 value=json.loads(r.stdout);path=out/'readonly-progress.json';path.write_bytes(base64.b64decode(value.pop('data'),validate=True))
 verify='import sys,json,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p["data"],validate=True);assert len(b)==p["bytes"] and hashlib.sha256(b).hexdigest()==p["sha256"];print(json.dumps(dict(saved_bytes_SHA_on112_passed=True,sha256=p["sha256"])))'
 q=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(dict(value,data=base64.b64encode(path.read_bytes()).decode())),text=True,capture_output=True,timeout=30);assert q.returncode==0,q.stderr
 with (out/'saved-report-SHA-on112.json').open('x') as f:f.write(q.stdout)
 print(json.dumps(dict(task_id=t.id,status=status,output=str(path),diagnostic_only=True,full_scientific_acceptance=False)))
if __name__=='__main__':main()
