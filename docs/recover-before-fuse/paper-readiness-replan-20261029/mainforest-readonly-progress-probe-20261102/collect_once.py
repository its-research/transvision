"""Collect only registered exact-task diagnostic report; all SHA runs on112."""
from pathlib import Path
import base64,datetime,json,shlex,subprocess
from urllib.parse import urlsplit
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
TARGET='6291e52825e245a08c9a113fd80d1707';SOURCE_SHA='a309d5f118350c186f4a0791d64c66679e4954e665d2d28863a1fd9fd00ecaac'
REMOTE=r'''
from pathlib import Path
import base64,datetime,hashlib,json,sys,urllib.request
p=json.load(sys.stdin);assert hashlib.sha256(base64.b64decode(p['source'],validate=True)).hexdigest()==p['source_sha256']=='a309d5f118350c186f4a0791d64c66679e4954e665d2d28863a1fd9fd00ecaac'
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
root=Path('/home/lbin/rbf-mainforest-readonly-progress-probe-preparation-20261102/terminal-readback');root.mkdir(exist_ok=False)
with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(p['url'],headers=p['headers']),timeout=90) as response:
 assert response.status==200;b=response.read(p['bytes']+1)
assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256']
v=json.loads(b);assert v['target']=='6291e52825e245a08c9a113fd80d1707' and v['diagnostic_task']==p['task_id'] and v['worker']=='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
for key in ['live_task_modified','signals_sent','GPU_calls','database_or_model_payloads_read','full_scientific_acceptance']:assert v[key] is False
assert v['task_specific_CPU_not_read'] is True and v['call_stack_not_read'] is True
assert isinstance(v['sample_wall_seconds'],(int,float)) and v['sample_wall_seconds']>=5
(root/'readonly-progress.json').write_bytes(b)
print(json.dumps(dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),remote_path=str(root/'readonly-progress.json'),diagnostic_only=True,numerical_acceptance=False)))
'''
def main():
 attempt=json.loads((H/'attempt.json').read_bytes());t=Task.get_task(task_id=attempt['task_id']);t.reload();status=str(t.status)
 if status not in ['completed','failed','stopped']:print(json.dumps(dict(held=True,status=status,collection_not_started=True)));return
 assert t.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7' and t.get_parameters()['General/target_task']==TARGET
 out=Path('/Volumes/Data/test/recover-before-fuse/mainforest6291-readonly-progress-terminal-20261102');out.mkdir(exist_ok=False)
 with (out/'platform-terminal.json').open('x') as f:json.dump(dict(task_id=t.id,status=status,worker=t.data.last_worker,started_UTC=str(t.data.started),completed_UTC=str(t.data.completed),artifact_names=list(t.artifacts),automatic_retry=False),f,indent=2)
 assert 'readonly-progress' in t.artifacts,'preserve platform terminal; missing report is not progress proof'
 a=t.artifacts['readonly-progress'];u=urlsplit(a.url);assert u.scheme=='http' and u.netloc=='10.100.34.118:8081' and 0<a.size<=512*1024
 payload=dict(source=base64.b64encode(t.data.script.diff.encode()).decode(),source_sha256=SOURCE_SHA,url=a.url,bytes=a.size,sha256=a.hash,task_id=t.id,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}))
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=120)
 with (out/'remote-collection-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
 assert r.returncode==0,r.stderr
 value=json.loads(r.stdout);path=out/'readonly-progress.json';path.write_bytes(base64.b64decode(value.pop('data'),validate=True))
 verify='import sys,json,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p["data"],validate=True);assert len(b)==p["bytes"] and hashlib.sha256(b).hexdigest()==p["sha256"];print(json.dumps(dict(saved_bytes_SHA_on112_passed=True,sha256=p["sha256"])))'
 q=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(dict(value,data=base64.b64encode(path.read_bytes()).decode())),text=True,capture_output=True,timeout=30);assert q.returncode==0,q.stderr
 with (out/'saved-report-SHA-on112.json').open('x') as f:f.write(q.stdout)
 print(json.dumps(dict(task_id=t.id,status=status,output=str(path),diagnostic_only=True,full_scientific_acceptance=False)))
if __name__=='__main__':main()
