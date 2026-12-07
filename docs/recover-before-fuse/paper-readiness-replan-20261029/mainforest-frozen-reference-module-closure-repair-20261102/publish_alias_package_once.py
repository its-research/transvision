"""Mac SDK metadata orchestration only; package SHA/upload/readback run112."""
from pathlib import Path
import argparse,json,subprocess,shlex,datetime,fcntl
from clearml import Task
from clearml.backend_api.session import Session
from clearml.backend_api.services import tasks
H=Path(__file__).absolute().parent;REC=H/'authorized-alias-job-publication.json'
REMOTE='/home/lbin/rbf-mainforest-reference-alias-publication-preparation-20261102/publish_alias_package_remote.py'
HOST='http://10.100.34.118:8081';SHA='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f';SIZE=1791462
def remote(mode,payload):
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B '+shlex.quote(REMOTE)+' '+mode],input=json.dumps(payload),capture_output=True,text=True)
 assert r.returncode==0,'112 publication step failed; preserve same attempt; no automatic retry'
 return json.loads(r.stdout)
def main():
 p=argparse.ArgumentParser();p.add_argument('--authorization',type=Path,required=True);args=p.parse_args();g=json.loads(args.authorization.read_bytes())
 assert g['approved'] is True and g['scope']=='mainforest2027_reference_alias_package_publication_once'
 assert g['bytes']==SIZE and g['sha256']==SHA and g['destination']==HOST
 with (H/'alias-publication.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not REC.exists(),'Inspect existing publication; never create a duplicate'
  pre=remote('preflight',dict(authorization=g));assert pre['entry_SHA256']==g['entry_SHA256'] and pre['source_SHA_verified'] is True and pre['bytes']==SIZE and pre['sha256']==SHA and pre['HTTP_uploads']==0
  state=dict(started=datetime.datetime.now().astimezone().isoformat(),status='create_requested',task_id=None,files=[],automatic_retry=False,Mac_computation=False,teacher_modified=False)
  def save():q=REC.with_name(REC.name+'.tmp');q.write_text(json.dumps(state,indent=2)+'\n');q.replace(REC)
  save();task=None
  try:
   task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='forest2027 reference alias original-source package publication once 20261102');state['task_id']=task.id;save();task.output_uri=HOST;task.mark_started()
   state['status']='remote_upload_and_complete_SHA_readback';save()
   row=remote('publish',dict(authorization=g,task_id=task.id,headers=Session().add_auth_headers({})))
   assert row['task_id']==task.id and row['bytes']==SIZE and row['sha256']==SHA and row['entry_SHA256']==g['entry_SHA256'] and row['full_byte_SHA_readback_passed'] is True and row['Mac_computation'] is False
   expected=HOST+'/Recover-Before-Fuse-Alias-Publication/'+task.id+'/artifacts/paired-runtime-job/paired-runtime-job-reference-alias-repair.tar.gz';assert row['url']==expected
   state['files']=[row];state['status']='registering_already_SHA_verified_asset';save()
   task._add_artifacts([tasks.Artifact(key='paired-runtime-job',type='custom',uri=row['url'],content_size=SIZE,hash=SHA)])
   task.reload();a=task.artifacts['paired-runtime-job'];assert a.url==expected and a.size==SIZE and a.hash==SHA
   task.mark_completed();state.update(status='completed',all_job_package_full_SHA_readback_passed=True,finished=datetime.datetime.now().astimezone().isoformat());save();print(json.dumps(state))
  except BaseException as exc:
   state.update(status='failed_no_automatic_retry',error_type=type(exc).__name__);save()
   if task is not None:task.mark_failed(status_reason='Publication failed; preserve same attempt; no automatic retry')
   raise
if __name__=='__main__':main()
