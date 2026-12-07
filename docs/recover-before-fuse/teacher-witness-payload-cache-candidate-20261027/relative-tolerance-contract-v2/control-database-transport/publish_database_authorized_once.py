"""Publish this exact compressed control DB only after its separate human authorization."""
from pathlib import Path
import argparse,datetime,gzip,hashlib,json
P=Path(__file__).resolve().parent;HOST='http://10.100.34.118:8081';SIZE=9496887;SHA='9b1bcaa71b4949366f1e477bce40edfb9ba98acac81b11830988d341c428ada9';RAW_SIZE=57012224;RAW_SHA='673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def check(path):
 assert Path(path).stat().st_size==SIZE and digest(path)==SHA
 n=0;h=hashlib.sha256()
 with gzip.open(path,'rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):n+=len(b);assert n<=RAW_SIZE;h.update(b)
 assert n==RAW_SIZE and h.hexdigest()==RAW_SHA
 return {'compressed_bytes':SIZE,'compressed_sha256':SHA,'decoded_bytes':n,'decoded_sha256':h.hexdigest()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args();package=P/'original-sealed-eight-event-control.sqlite.gz';proof=check(package);manifest=json.loads((P/'compressed-database-input-full-readback.json').read_bytes());assert manifest['compressed_database']['sha256']==SHA and manifest['source_database']['sha256']==RAW_SHA;assert digest(manifest['source_database']['path'])==RAW_SHA
 if a.preflight_only:print(json.dumps({'local_preflight_passed':True,**proof,'publication_performed':False,'ClearML_contacted':False,'authorization_record_required_for_execution':True}));return
 auth_path=P/'human-database-publication-authorization.json';auth=json.loads(auth_path.read_bytes());assert auth['approved_sha256']==SHA and auth['approved_bytes']==SIZE and auth['destination']==HOST and auth['scope']=='publish_database_and_compressed_decoded_SHA_readback_only' and auth['direct_human_approval_received'] is True
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 record=P/'database-authorized-publication.json';assert not record.exists(),'Inspect prior outcome, never create a duplicate/retry automatically.'
 state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'registration_create_requested',**proof,'authorization_sha256':digest(auth_path),'publication_only':True,'compute_task_enqueued':False,'teacher_modified':False}
 def save():
  tmp=P/'database-authorized-publication.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(record)
 with record.open('x') as f:f.write(json.dumps(state,indent=2)+'\n')
 try:
  task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher cache original8-event DB authorized publication only 20261027',task_type=Task.TaskTypes.data_processing);state.update(registration_task_id=task.id,stage='artifact_upload_requested');save();task.output_uri=HOST;task.upload_artifact('original-sealed-control-database',artifact_object=str(package),wait_on_upload=True);task.reload();artifact=task.artifacts['original-sealed-control-database'];assert artifact.url.startswith(HOST+'/') and artifact.hash==SHA and artifact.size==SIZE;state.update(stage='registered_SHA_passed',url=artifact.url);save()
  target=P/'published-control-database-full-readback.sqlite.gz';session=Session();n=0;h=hashlib.sha256()
  with requests.get(artifact.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with target.open('xb') as f:
    for b in iter(lambda:response.raw.read(1024**2),b''):n+=len(b);assert n<=SIZE;h.update(b);f.write(b)
  assert n==SIZE and h.hexdigest()==SHA;assert check(target)==proof and check(package)==proof;assert digest(manifest['source_database']['path'])==RAW_SHA
  task.reload();assert str(task.status)=='created' and not getattr(task.data.execution,'queue',None)
  state.update(stage='full_compressed_and_decoded_SHA_readback_passed',readback_at=datetime.datetime.now().astimezone().isoformat(),readback_path=str(target),registry_status='created',not_enqueued=True,numeric_control_executed=False,source_database_preserved=True,full46_accepted=False);save();print(json.dumps({'registry_task_id':task.id,'stage':state['stage'],**proof,'teacher_modified':False,'numeric_control_executed':False}))
 except BaseException as e:state.update(failure_type=type(e).__name__,failure_message=str(e),automatic_retry=False);save();raise
if __name__=='__main__':main()
