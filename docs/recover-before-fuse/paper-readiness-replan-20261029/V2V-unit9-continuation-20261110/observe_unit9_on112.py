"""Read only this unit9 task and its controller; persist a small local snapshot."""
from pathlib import Path
import datetime
import json
import shlex
import subprocess

D = Path(__file__).resolve().parent
remote = r'''
from pathlib import Path
from clearml import Task
from clearml.backend_api.session.client import APIClient
from clearml.backend_api.session import Session
import hashlib,json,datetime,requests,os
r=Path('/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109')
t=Task.get_task(task_id='d3a1c0f3992548e28ec09dca460e069d');d=t.data.to_dict()
assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()=='301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd'
workers=[]
for w in APIClient().workers.get_all().response:
 if w.id.startswith('ubuntu26-2:'):
  q=w.to_dict();workers.append({k:q.get(k) for k in ['id','last_activity_time','task','queues']})
lines=t.get_reported_console_output(number_of_reports=100)
progress=[]
for line in lines:
 for row in line.splitlines():
  try: v=json.loads(row)
  except ValueError: continue
  if isinstance(v,dict) and v.get('phase')=='complete_original_sequence_running':progress.append({k:v.get(k) for k in ['phase','unit_index','wall_seconds','process_CPU_seconds','output_bytes']})
flags={name:any(phrase in line for line in lines) for name,phrase in [('environment_ready','Environment setup completed successfully'),('entry_started','Starting Task Execution'),('DNS_warning','Temporary failure resolving')]}
reports={}
fields={
 'runtime-admission-result':['CUDA_runtime_admitted','physical_gpu_uuids','reports','full_replay_accepted'],
 'complete-unit-resource':['physical_gpu_uuids','CPU_affinity','MemAvailable_bytes','disk_free_before_bytes','original_unit','teacher_modified'],
 'complete-unit-result':['events','wall_seconds','archive_remote_readback','independent_numeric_accepted'],
}
for name,selected in fields.items():
 if name in t.artifacts:
  a=t.artifacts[name]
  assert a.url.startswith('http://10.100.34.118:8081/')
  q=requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),allow_redirects=False,timeout=(15,120));q.raise_for_status();raw=q.content
  assert len(raw)==a.size and hashlib.sha256(raw).hexdigest()==a.hash
  value=json.loads(raw);reports[name]=dict(bytes=a.size,sha256=a.hash,full_SHA_readback=True,fields={k:value[k] for k in selected if k in value})
controller={}
for name in ['unit9-chain-controller-process.json','unit9-chain-controller-current.json']:
 p=r/name
 if p.exists():controller[name]=json.loads(p.read_bytes())
process=controller.get('unit9-chain-controller-process.json',{})
if process.get('pid'):controller['process_exists']=Path('/proc/'+str(process['pid'])).exists()
print(json.dumps(dict(observed_at=datetime.datetime.now().astimezone().isoformat(),task_id=t.id,status=str(t.status),project=d.get('project'),started=d.get('started'),completed=d.get('completed'),last_worker=d.get('last_worker'),source_SHA_verified=True,artifacts=[dict(name=k,bytes=a.size,sha256=a.hash) for k,a in t.artifacts.items()],verified_small_reports=reports,production_progress=progress[-2:],log_stage_flags=flags,workers=workers,controller=controller,web_host=Session.get_app_server_host()),default=str))
'''
command = "env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/lbin/rbf-clearml-sdk215-site-20261104 CLEARML_LOG_LEVEL=ERROR python3 -c " + shlex.quote(remote)
result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "lbin@10.100.35.112", command], capture_output=True, text=True)
if result.returncode:
    print(result.stderr)
    raise SystemExit(result.returncode)
value = json.loads(result.stdout)
stamp = datetime.datetime.fromisoformat(value["observed_at"]).strftime("%Y%m%dT%H%M%S")
with (D / ("observation-" + stamp + ".json")).open("x") as stream:
    stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
summary = {key: value.get(key) for key in ("observed_at", "task_id", "status", "started", "completed", "last_worker", "source_SHA_verified", "log_stage_flags")}
summary["production_progress"] = value.get("production_progress", [])
summary["artifact_names"] = [item["name"] for item in value["artifacts"]]
summary["CUDA_runtime_admitted"] = value["verified_small_reports"].get("runtime-admission-result", {}).get("fields", {}).get("CUDA_runtime_admitted")
summary["controller_state"] = value["controller"].get("unit9-chain-controller-current.json")
summary["controller_process_exists"] = value["controller"].get("process_exists")
print(json.dumps(summary, ensure_ascii=False))
