"""Single explicitly approved resource probe; never launch scientific work."""
from pathlib import Path
import argparse,datetime,hashlib,json,os
H=Path(__file__).resolve().parent
API="http://10.100.35.118:8008";DEST="http://10.100.34.118:8081"
QUEUE="5a84454c072349069e7b61af38637c6d"
WORKERS={"10.100.34.130-5090:gpu0,1,2,3","10.100.34.130-5090:gpu4,5,6,7"}
SHA="b280469755c2aad1e633a47e035ffe775e484456846ae6889c5facacede8a3e2"
def authority(g):
 assert g["approved"] is True and g["actual_user_reply"]
 assert g["scope"]=="teacher1337_four_A100_readonly_resource_probe_publication_once"
 assert g["source_SHA256"]==SHA and g["source_bytes"]==4661
 assert g["api"]==API and g["files"]==DEST
 assert type(g["maximum_attempts"]) is int and g["maximum_attempts"]==1 and g["automatic_retry"] is False
 assert g["scientific_execution"] is False

def gate(workers,queues,now):
 a=[w for w in workers if w["id"].startswith("10.100.34.130-5090:gpu")]
 assert len(a)==3 and len({w["id"] for w in a})==3
 for w in a:
  age=(now-datetime.datetime.fromisoformat(w["last_activity_time"].replace("Z","+00:00"))).total_seconds();assert 0<=age<=120
 consumers={w["id"] for w in workers if any(q.get("id")==QUEUE for q in w.get("queues",[]))};assert consumers==WORKERS
 for qid in [QUEUE,"e02ffdb014bd40469d9df9d24d5c0138"]:
  match=[q for q in queues if q["id"]==qid];assert len(match)==1 and not match[0].get("entries")
 candidates=[]
 for w in a:
  if w["id"] not in WORKERS or w.get("task"):continue
  cards=set(w["id"].split(":gpu")[1].split(","))
  assert all(not (cards & set(x["id"].split(":gpu")[1].split(","))) for x in a if x.get("task"))
  candidates.append(w["id"])
 assert candidates,"no nonoverlapping idle four-card worker"
 return sorted(candidates)

def api(s,service,action,payload):
 r=s.send_request(service=service,action=action,json=payload);r.raise_for_status();j=r.json();assert j["meta"]["result_code"]==200;return j["data"]

def main():
 assert __import__("sys").platform=="linux" and not __import__("sys").flags.optimize
 ap=argparse.ArgumentParser();ap.add_argument("--authorization",type=Path,required=True);args=ap.parse_args()
 g=json.loads(args.authorization.read_bytes());authority(g)
 raw=(H/"resource_probe.py").read_bytes();assert len(raw)==4661 and hashlib.sha256(raw).hexdigest()==SHA
 p=json.loads((H/"prepared-plan.json").read_bytes());assert p["source_SHA256"]==SHA
 os.environ["CLEARML_API_HOST"]=API;os.environ["CLEARML_FILES_HOST"]=DEST
 from clearml import Task
 from clearml.backend_api.session import Session
 s=Session();candidates=gate(api(s,"workers","get_all",{})["workers"],api(s,"queues","get_all",{})["queues"],datetime.datetime.now(datetime.timezone.utc))
 attempt=H/"attempt.json"
 state=dict(at=datetime.datetime.now().astimezone().isoformat(),stage="create_requested",task_id=None,source_SHA256=SHA,candidates=candidates,queue=QUEUE,automatic_retry=False)
 with attempt.open("x") as f:json.dump(state,f,indent=2)
 def save():attempt.write_text(json.dumps(state,indent=2)+"\n")
 try:
  t=Task.create(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name="teacher1337 four A100 resource route admission once 20261109",task_type=Task.TaskTypes.testing)
  state["task_id"]=t.id;save()
  script=dict(repository="",entry_point="resource_probe.py",working_dir=".",diff=raw.decode(),requirements={"pip":"clearml==2.1.2"},binary="python")
  container=dict(image=p["image"],arguments="-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility",setup_shell_script="")
  api(s,"tasks","edit",dict(task=t.id,script=script,container=container))
  t.output_uri=DEST;t.set_parameters({"General/purpose":"teacher1337_resource_observation_only","General/scientific_execution":False});t.reload()
  assert t.data.script.diff==raw.decode() and t.data.to_dict()["container"]==container
  gate(api(s,"workers","get_all",{})["workers"],api(s,"queues","get_all",{})["queues"],datetime.datetime.now(datetime.timezone.utc))
  state["stage"]="enqueue_requested";save();Task.enqueue(t,queue_id=QUEUE);t.reload();state.update(stage="submitted",status=str(t.status));save();print(json.dumps(state))
 except BaseException as e:state.update(stage="failed_preserve_no_retry",error_type=type(e).__name__,error=str(e));save();raise
if __name__=="__main__":main()
