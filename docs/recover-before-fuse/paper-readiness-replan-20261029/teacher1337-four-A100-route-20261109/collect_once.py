"""Read only the registered resource report; hash and save on112."""
from pathlib import Path
import datetime,hashlib,json,os,urllib.request
from urllib.parse import urlsplit
H=Path(__file__).resolve().parent
DEST="http://10.100.34.118:8081"
SHA="b280469755c2aad1e633a47e035ffe775e484456846ae6889c5facacede8a3e2"
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None

def validate(value,tid,worker,status):
 assert value["task_id"]==tid and value["worker"]==worker
 assert value["source_SHA256"]==SHA
 for k in ["numerical_execution","model_or_database_read","resource_caps_added","CUDA_disabled_by_probe","existing_tasks_modified","full_teacher_input_or_storage_capacity_admitted"]:assert value[k] is False,k
 if status=="completed":
  assert value["observation_complete"] is True and value["physical_four_card_group_idle_at_observation"] is True
  assert len(value["gpus"])==4 and len({x["uuid"] for x in value["gpus"]})==4
  assert value["runtime"]["machine"]=="x86_64"
 return True

def main():
 assert __import__("sys").platform=="linux" and not __import__("sys").flags.optimize
 os.environ["CLEARML_API_HOST"]="http://10.100.35.118:8008";os.environ["CLEARML_FILES_HOST"]=DEST
 from clearml import Task
 from clearml.backend_api.session import Session
 state=json.loads((H/"attempt.json").read_bytes());assert state["task_id"]
 t=Task.get_task(task_id=state["task_id"]);t.reload();status=str(t.status)
 if status not in ["completed","failed","stopped"]:print(json.dumps(dict(waiting_for_same_task=t.id,status=status)));return
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==SHA
 worker=t.data.last_worker;assert worker in ["10.100.34.18-A100:gpu0,1,2,3","10.100.34.18-A100:gpu4,5,6,7"]
 out=H/"terminal-readback-once";out.mkdir(exist_ok=False)
 (out/"platform-terminal.json").write_text(json.dumps(dict(task=t.id,status=status,worker=worker,started=str(t.data.started),completed=str(t.data.completed),artifacts=list(t.artifacts)),indent=2)+"\n")
 assert set(t.artifacts)=={"resource"},"missing/unexpected reports; preserve failed attempt"
 a=t.artifacts["resource"];u=urlsplit(a.url);assert u.scheme=="http" and u.netloc=="10.100.34.118:8081" and 0<a.size<=2*1024**2
 headers=Session().add_auth_headers({"Accept-Encoding":"identity"})
 with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(a.url,headers=headers),timeout=60) as r:
  assert r.status==200;b=r.read(a.size+1)
 assert len(b)==a.size and hashlib.sha256(b).hexdigest()==a.hash
 (out/"resource.json").write_bytes(b);assert (out/"resource.json").read_bytes()==b
 v=json.loads(b);validate(v,t.id,worker,status)
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),task=t.id,status=status,worker=worker,registered_full_SHA=a.hash,bytes=len(b),full_saved_readback_passed=True,resource_observation_only=True,full_teacher_input_or_storage_capacity_admitted=False,scientific_execution=False,Mac_computation=False,automatic_retry=False)
 (out/"complete-readback.json").write_text(json.dumps(proof,indent=2)+"\n");print(json.dumps(proof))
if __name__=="__main__":main()
