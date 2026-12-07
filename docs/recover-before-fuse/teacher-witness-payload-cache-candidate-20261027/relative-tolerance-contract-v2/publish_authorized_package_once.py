"""Publish exactly the human-approved v2 package, then full-byte/member readback. No execution dispatch."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,json,tarfile
import requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent;HOST='http://10.100.34.118:8081';DIGEST='86d7addade53df467ed6dad9d8510a7e55bab15aada89a2c462bf3cfb3530882';SIZE=735836
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 auth=P/'human-publication-authorization.json';a=json.loads(auth.read_bytes());assert a['approved_sha256']==DIGEST and a['approved_bytes']==SIZE and a['destination']==HOST and a['user_answer']=='批准修正版发布并SHA读回' and a['scope']=='publish_and_full_SHA_readback_only'
 package=P/'linux-prefix-cache-control-inputs.tar.gz';proof=json.loads((P/'linux-control-package-full-readback.json').read_bytes());assert package.stat().st_size==SIZE==proof['archive_bytes'] and sha(package)==DIGEST==proof['archive_sha256'];assert len(proof['members'])==19
 def check_members(path):
  seen=set()
  with tarfile.open(path) as t:
   for member in t:
    name=PurePosixPath(member.name);assert member.isfile() and not name.is_absolute() and '..' not in name.parts and member.name in proof['members'] and member.name not in seen
    raw=t.extractfile(member).read();row=proof['members'][member.name];assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'];seen.add(member.name)
  assert seen==set(proof['members']);return len(seen)
 check_members(package);state_path=P/'authorized-publication.json';assert not state_path.exists(),'Inspect prior outcome before any new publication; no automatic duplicate/retry.'
 state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'registration_create_requested','package_sha256':DIGEST,'bytes':SIZE,'authorization_path':str(auth),'authorization_sha256':sha(auth),'destination':HOST,'publication_only':True,'compute_task_enqueued':False,'teacher_modified':False}
 with state_path.open('x') as f:f.write(json.dumps(state,indent=2)+'\n')
 def save():
  temp=P/'authorized-publication.json.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_path)
 try:
  task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 witness cache v2 approved publication only 20261027',task_type=Task.TaskTypes.data_processing);state['registration_task_id']=task.id;state['stage']='artifact_upload_requested';save();task.output_uri=HOST
  task.upload_artifact('frozen-cache-control-v2',artifact_object=str(package),wait_on_upload=True);task.reload();artifact=task.artifacts['frozen-cache-control-v2'];assert artifact.url.startswith(HOST+'/') and artifact.hash==DIGEST and artifact.size==SIZE
  state.update(stage='registered_artifact_SHA_and_size_passed',url=artifact.url,task_status=str(task.status));save()
  target=P/'published-package-full-readback.tar.gz';h=hashlib.sha256();n=0;session=Session()
  with requests.get(artifact.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with target.open('xb') as f:
    for block in iter(lambda:response.raw.read(1024**2),b''):
     n+=len(block);assert n<=SIZE;h.update(block);f.write(block)
  assert n==SIZE and h.hexdigest()==DIGEST and sha(target)==DIGEST
  members=check_members(target);assert sha(package)==DIGEST
  task.reload();assert str(task.status)=='created';queue=getattr(getattr(task.data,'execution',None),'queue',None);assert not queue
  state.update(stage='full_archive_and19_member_SHA_readback_passed',readback_at=datetime.datetime.now().astimezone().isoformat(),readback_path=str(target),readback_sha256=sha(target),members_verified=members,task_status=str(task.status),task_not_enqueued=True,teacher_started_stopped_or_changed=False,full46_accepted=False)
  save();assert json.loads(state_path.read_bytes())==state
  print(json.dumps({'registration_task_id':task.id,'stage':state['stage'],'bytes':SIZE,'members_verified':members,'sha256':DIGEST,'task_status':str(task.status),'compute_task_enqueued':False,'teacher_modified':False}))
 except BaseException as error:
  state.update(failure_type=type(error).__name__,failure_message=str(error),automatic_retry=False);save();raise
if __name__=='__main__':main()
