"""One separately authorized transport repair; preserve the same publication task."""
import os
# Must precede first SDK/storage import: its file-server-host classification is cached.
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
from pathlib import Path
import argparse,datetime,hashlib,json,tarfile
HERE=Path(__file__).resolve().parent
TASK='8cef22f2d4e942daa6af344727b3ac58'
SHA='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
DEST='http://10.100.34.118:8081'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);a=ap.parse_args()
 assert sha(a.authorization)==a.authorization_sha256;auth=json.loads(a.authorization.read_bytes())
 assert auth['approved'] and auth['direct_human_reply_received'] and auth['retry_count']==1
 assert auth['scope']=='teacher3407_overlay_same_task_auth_transport_retry_once'
 assert auth['package_sha256']==SHA and auth['publication_task_id']==TASK and auth['destination']==DEST
 original=json.loads((HERE/'overlay-publication-initial-401.json').read_bytes());assert original['task_id']==TASK and original['sha256']==SHA
 control=json.loads((HERE/'same-task-auth-repair-readonly-preflight.json').read_bytes())
 assert control['fresh_process_explicit_FILES_HOST_attaches_auth'] and control['existing_authorized_base_artifact_HEAD_status']==200
 package=HERE/'candidate-source-overlay.tar';assert sha(package)==SHA and package.stat().st_size==11438080
 marker=HERE/'same-task-auth-repair-attempt.json';assert not marker.exists(),'Inspect same attempt, never duplicate an unknown outcome'
 state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='same_task_transport_repair_requested',task_id=TASK,
  sha256=SHA,bytes=11438080,destination=DEST,authorization_sha256=a.authorization_sha256,
  scientific_task_submitted=False,explicit_publication_authorized=True,numerical_once_authorization_unused=True)
 def save():marker.write_text(json.dumps(state,indent=2)+'\n')
 with marker.open('x') as f:json.dump(state,f,indent=2)
 import requests
 from clearml import Task
 from clearml.backend_api.session import Session
 from clearml.storage.helper import _HttpDriver
 assert _HttpDriver._Container(DEST)._should_attach_auth_header()
 task=Task.get_task(task_id=TASK);task.reload();task.output_uri=DEST
 if 'candidate-source-overlay' not in task.artifacts:
  task.upload_artifact('candidate-source-overlay',artifact_object=str(package),wait_on_upload=True);task.reload()
 artifact=task.artifacts['candidate-source-overlay'];assert artifact.hash==SHA and artifact.size==11438080 and artifact.url.startswith(DEST+'/')
 state.update(stage='uploaded',url=artifact.url);save();target=HERE/'overlay-auth-repaired-published-readback.tar'
 with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,timeout=(20,120),allow_redirects=False) as r:
  assert r.status_code==200;r.raw.decode_content=False
  with target.open('xb') as f:
   for block in iter(lambda:r.raw.read(4194304),b''):f.write(block)
 assert target.stat().st_size==11438080 and sha(target)==SHA
 with tarfile.open(target) as archive:
  assert len(archive.getmembers())==9
  for member in archive:
   assert member.isfile() and Path(member.name).name==member.name
   assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==sha(HERE/'entry'/member.name)
 state.update(stage='full_SHA_readback_passed',all9_members_SHA_equal=True,readback_path=str(target),
  transport_fix='CLEARML_FILES_HOST set before SDK import, same authorized endpoint/task/package retained')
 save();(HERE/'overlay-publication.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))

if __name__=='__main__':main()
