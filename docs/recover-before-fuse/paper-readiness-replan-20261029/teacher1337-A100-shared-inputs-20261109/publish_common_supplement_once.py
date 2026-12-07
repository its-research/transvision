"""Explicitly authorized one-time publication only; no scientific dispatch."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, sys
ROOT=Path(__file__).resolve().parent
SIZE=139192320
SHA="1a8b4760929762f62391358776f35d0caa9999d355c4fa3664b0992d8c40dd45"
API="http://10.100.35.118:8008"
HOST="http://10.100.34.118:8081"
SCOPE="teacher1337-A100-common-supplement-publication-once"
def validate(g):
 assert g.get("approved") is True
 assert g.get("scope")==SCOPE
 assert g.get("destination")==HOST and g.get("API")==API
 assert g.get("bytes")==SIZE and g.get("SHA256")==SHA and g.get("members")==78
 assert type(g.get("attempts")) is int and g["attempts"]==1
 assert g.get("automatic_retry") is False
 assert isinstance(g.get("actual_human_reply"),str) and g["actual_human_reply"].strip()
 assert isinstance(g.get("request_reference"),str) and g["request_reference"].strip()
 assert g.get("scientific_execution_included") is False
 return True
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
 return h.hexdigest()
def save(p,d):
 with Path(p).open("x") as f:json.dump(d,f,indent=2);f.write("\n")
def main():
 assert sys.platform=="linux" and not sys.flags.optimize
 ap=argparse.ArgumentParser();ap.add_argument("--authorization",type=Path,required=True);ap.add_argument("--execute-authorized-once",action="store_true");args=ap.parse_args()
 assert args.execute_authorized_once
 grant=json.loads(args.authorization.read_bytes());validate(grant)
 artifact=ROOT/"common-supplement.tar"
 assert artifact.is_file() and not artifact.is_symlink() and artifact.stat().st_size==SIZE and sha(artifact)==SHA
 evidence=json.loads((ROOT/"common-supplement-readback.json").read_bytes())
 assert evidence["all_members_full_SHA_readback"] and evidence["archive_SHA256"]==SHA and evidence["members"]==78
 os.environ["CLEARML_API_HOST"]=API;os.environ["CLEARML_FILES_HOST"]=HOST
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 assert Session.get_api_server_host()==API and Session.get_files_server_host()==HOST
 out=ROOT/"authorized-common-publication-once";out.mkdir(exist_ok=False)
 save(out/"started.json",dict(at=datetime.datetime.now().astimezone().isoformat(),authorization=grant,automatic_retry=False))
 task=None
 try:
  task=Task.create(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name="teacher1337 A100 original shared supplement publication 20261109",task_type=Task.TaskTypes.data_processing,detect_repository=False,packages=False)
  save(out/"Task.json",dict(task_id=task.id,API=API,destination=HOST))
  task.output_uri=HOST;task.mark_started()
  assert task.upload_artifact(name="teacher1337-common-supplement",artifact_object=str(artifact),delete_after_upload=False,wait_on_upload=True,retries=0)
  task.reload();a=task.artifacts["teacher1337-common-supplement"]
  from urllib.parse import urlsplit
  u=urlsplit(a.url);assert u.scheme=="http" and u.netloc=="10.100.34.118:8081"
  assert a.size==SIZE and a.hash==SHA
  h=hashlib.sha256();n=0
  with requests.get(a.url,headers=Session().add_auth_headers({"Accept-Encoding":"identity"}),stream=True,allow_redirects=False,timeout=(15,180)) as response:
   assert response.status_code==200 and response.headers.get("Content-Encoding","identity")=="identity";response.raw.decode_content=False
   for b in iter(lambda:response.raw.read(4*1024**2),b""):
    n+=len(b);assert n<=SIZE;h.update(b)
  assert n==SIZE and h.hexdigest()==SHA and sha(artifact)==SHA
  save(out/"complete-readback.json",dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,url=a.url,bytes=n,SHA256=h.hexdigest(),registered_and_full_HTTP_SHA_passed=True,source_preserved=True,scientific_execution=False,Mac_computation=False))
  task.mark_completed();task.reload();assert str(task.status)=="completed"
  save(out/"terminal.json",dict(task_id=task.id,status=str(task.status),automatic_retry=False));print(json.dumps(dict(task_id=task.id,status="completed",bytes=n,SHA256=SHA)))
 except BaseException as e:
  save(out/"failure.json",dict(error_type=type(e).__name__,automatic_retry=False,task_id=task.id if task else None))
  if task:task.mark_failed(status_reason="Publication failed; retain all evidence and do not retry")
  raise
if __name__=="__main__":main()
