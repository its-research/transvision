"""Publish this exact verifier-source/input-manifest overlay after its human grant."""
from pathlib import Path
import argparse,datetime,hashlib,json,tarfile
HERE=Path(__file__).resolve().parent
SHA='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
DEST='http://10.100.34.118:8081'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);a=ap.parse_args()
 assert sha(a.authorization)==a.authorization_sha256
 auth=json.loads(a.authorization.read_bytes())
 assert auth['direct_human_reply_received'] and auth['approved'] and auth['scope']=='teacher3407_remaining45_A100_source_overlay_publication_once'
 assert auth['package_sha256']==SHA and auth['destination']==DEST and auth['publication_count']==1
 package=HERE/'candidate-source-overlay.tar';assert sha(package)==SHA and package.stat().st_size==11438080
 prep=json.loads((HERE/'remaining45-bootstrap-and-overlay-preparation.json').read_bytes());assert prep['overlay_SHA']==SHA
 with tarfile.open(package) as archive:
  members=list(archive);assert len(members)==9 and all(m.isfile() and Path(m.name).name==m.name for m in members)
  for m in members:assert hashlib.sha256(archive.extractfile(m).read()).hexdigest()==sha(HERE/'entry'/m.name)
 record=HERE/'overlay-publication.json';assert not record.exists(),'Inspect the same attempt; never duplicate an unknown outcome'
 state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage='create_requested',sha256=SHA,bytes=11438080,
  authorization_sha256=a.authorization_sha256,explicit_publication_authorized=True,destination=DEST,task_id=None)
 def save():record.write_text(json.dumps(state,indent=2)+'\n')
 with record.open('x') as f:json.dump(state,f,indent=2)
 import requests
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 remaining45 A100 exact source overlay',task_type=Task.TaskTypes.data_processing)
 state['task_id']=task.id;save();task.output_uri=DEST
 task.upload_artifact('candidate-source-overlay',artifact_object=str(package),wait_on_upload=True);task.reload()
 artifact=task.artifacts['candidate-source-overlay'];assert artifact.hash==SHA and artifact.size==11438080 and artifact.url.startswith(DEST+'/')
 state.update(stage='uploaded',url=artifact.url);save();target=HERE/'overlay-published-readback.tar'
 with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,timeout=(20,120),allow_redirects=False) as r:
  assert r.status_code==200;r.raw.decode_content=False
  with target.open('xb') as f:
   for block in iter(lambda:r.raw.read(4194304),b''):f.write(block)
 assert target.stat().st_size==11438080 and sha(target)==SHA
 with tarfile.open(target) as archive:
  assert len(archive.getmembers())==9
  for member in archive:assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==sha(HERE/'entry'/member.name)
 state.update(stage='full_SHA_readback_passed',all9_members_SHA_equal=True,readback_path=str(target));save();print(json.dumps(state))

if __name__=='__main__':main()
