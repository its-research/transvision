"""Mac metadata only; all payload SHA, upload and full readback on112."""
from pathlib import Path
import json,subprocess,shlex,datetime,fcntl,argparse,os
D=Path(__file__).absolute().parent
SIZE=9072640
SHA='7f446a4de49fa1ba4b4aa438e04459cef9858ad3da0fcf84f61e7ae20260df49'
HOST='http://10.100.34.118:8081'
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,datetime,re
p=json.load(sys.stdin);R=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/ubuntu26-source-bundle-preparation-20261102/full-execution-dependency-delta-20261103');f=R/'unit6-full-execution-dependency-delta.tar'
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(8388608),b''):h.update(b)
 return h.hexdigest()
assert p['approved'] is True and p['bytes']==9072640 and p['sha256']=='7f446a4de49fa1ba4b4aa438e04459cef9858ad3da0fcf84f61e7ae20260df49' and p['destination']=='http://10.100.34.118:8081'
grant=p['authorization'];assert grant['approved'] is True and grant['scope']=='V2V-unit6-full-execution-dependency-delta-publication-once'
assert grant['explicit_user_approval_reference'] and grant['destination']==p['destination'] and grant['bytes']==p['bytes'] and grant['sha256']==p['sha256']
assert grant['members']==188 and type(grant['attempts']) is int and grant['attempts']==1 and grant['automatic_retry'] is False
assert f.stat().st_size==p['bytes'] and sha(f)==p['sha256']
if p['mode']=='preflight':print(json.dumps(dict(source_SHA_passed=True,bytes=p['bytes'],sha256=p['sha256'])));sys.exit(0)
assert p['mode']=='publish' and re.fullmatch('[0-9a-f]{32}',p['task_id'])
O=R/'authorized-delta-publication-once';O.mkdir(exist_ok=False)
(O/'started.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=p['task_id'],automatic_retry=False)))
import requests
key='Recover-Before-Fuse-V2V-Publication/'+p['task_id']+'/artifacts/full-execution-dependency-delta/unit6-full-execution-dependency-delta.tar';url=p['destination']+'/'+key
try:
 before=f.stat()
 with f.open('rb') as stream:r=requests.post(p['destination'],headers=p['headers'],files={key:(key,stream,'application/x-tar')},timeout=(15,180),allow_redirects=False)
 assert r.status_code==200,'upload status '+str(r.status_code)
 h=hashlib.sha256();n=0
 with requests.get(url,headers=dict(p['headers'],**{'Accept-Encoding':'identity'}),stream=True,timeout=(15,180),allow_redirects=False) as r:
  assert r.status_code==200 and r.headers.get('Content-Encoding','identity')=='identity';r.raw.decode_content=False
  for b in iter(lambda:r.raw.read(8388608),b''):n+=len(b);assert n<=p['bytes'];h.update(b)
 after=f.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
 assert n==p['bytes'] and h.hexdigest()==p['sha256']
 out=dict(task_id=p['task_id'],url=url,bytes=n,sha256=h.hexdigest(),complete_HTTP_SHA_readback_passed=True,Mac_computation=False,finished=datetime.datetime.now().astimezone().isoformat())
 (O/'complete.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
except BaseException as exc:
 (O/'failure.json').write_text(json.dumps(dict(error_type=type(exc).__name__,automatic_retry=False)));raise
'''
def validate_authorization(grant):
 assert grant['approved'] is True and grant['scope']=='V2V-unit6-full-execution-dependency-delta-publication-once'
 assert grant['explicit_user_approval_reference'] and grant['bytes']==SIZE and grant['sha256']==SHA and grant['destination']==HOST
 assert grant['members']==188 and type(grant['attempts']) is int and grant['attempts']==1 and grant['automatic_retry'] is False

def remote(mode,grant,**kw):
 validate_authorization(grant)
 p=dict(mode=mode,approved=True,authorization=grant,bytes=SIZE,sha256=SHA,destination=HOST,**kw)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
 assert r.returncode==0,'112 publication failed; no automatic retry: '+r.stderr
 return json.loads(r.stdout)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--execute-authorized-once',action='store_true');a=ap.parse_args()
 assert a.execute_authorized_once,'Explicit once-execution flag required'
 grant=json.loads(a.authorization.read_bytes());validate_authorization(grant)
 os.environ['CLEARML_FILES_HOST']=HOST
 from clearml import Task
 from clearml.backend_api.session import Session
 from clearml.backend_api.services import tasks
 assert Session.get_api_server_host()=='http://10.100.35.118:8008' and Session.get_files_server_host()==HOST
 with (D/'unit6-delta-publication.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);record=D/'unit6-delta-authorized-publication.json';assert not record.exists(),'Existing attempt must be inspected'
  pre=remote('preflight',grant);assert pre['source_SHA_passed']
  state=dict(started=datetime.datetime.now().astimezone().isoformat(),status='create_requested',authorization_reference=grant['explicit_user_approval_reference'],authorization_scope=grant['scope'],bytes=SIZE,sha256=SHA,automatic_retry=False,Mac_computation=False)
  def save():q=record.with_suffix('.tmp');q.write_text(json.dumps(state,indent=2)+'\n');q.replace(record)
  save();task=None
  try:
   task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='V2V unit6 original dependency delta publication once 20261103');state['task_id']=task.id;save();task.output_uri=HOST;task.mark_started()
   row=remote('publish',grant,task_id=task.id,headers=Session().add_auth_headers({}));assert row['complete_HTTP_SHA_readback_passed'] and row['bytes']==SIZE and row['sha256']==SHA
   state['remote_readback']=row;save()
   task._add_artifacts([tasks.Artifact(key='full-execution-dependency-delta',type='custom',uri=row['url'],content_size=SIZE,hash=SHA)])
   task.reload();a=task.artifacts['full-execution-dependency-delta'];assert a.url==row['url'] and a.size==SIZE and a.hash==SHA
   task.mark_completed();state.update(status='completed',finished=datetime.datetime.now().astimezone().isoformat());save();print(json.dumps(state))
  except BaseException as exc:
   state.update(status='failed_no_automatic_retry',error_type=type(exc).__name__);save()
   if task:task.mark_failed(status_reason='Publication failed; preserve results, no automatic retry')
   raise
if __name__=='__main__':main()
