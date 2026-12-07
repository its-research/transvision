"""Read live new task events; persist the actual fit gate only after verified application output."""
import datetime,hashlib,json
from pathlib import Path
from clearml import Task
from clearml.backend_api.session.client import APIClient
ROOT=Path(__file__).resolve().parent
state=json.loads((ROOT/'submission.json').read_bytes());api=APIClient();out=[]
for seed,j in state['jobs'].items():
 t=Task.get_task(task_id=j['task_id']);d=t.data.to_dict();r=api.events.get_task_log(task=t.id,batch_size=1000,navigate_earlier=True,order='asc').response.to_dict();events=r.get('events',[])
 parsed=[];errors=[]
 for e in events:
  for line in e.get('msg','').splitlines():
   try:v=json.loads(line)
   except (ValueError,TypeError):
    if any(x in line for x in ('ModuleNotFoundError:','RuntimeError:','ValueError:','Error:','Traceback (','ChildFailedError')):errors.append(dict(timestamp=e.get('timestamp'),text=line[:1200]))
    continue
   if isinstance(v,dict) and 'stage' in v:parsed.append(dict(timestamp=e.get('timestamp'),data=v))
 result=dict(seed=seed,task_id=t.id,status=str(t.status),last_worker=d.get('last_worker'),last_update=d.get('last_update'),last_application_events=parsed[-6:],errors=errors[-12:],artifacts=list(t.artifacts))
 if seed=='1337' and str(t.status) in ('in_progress','completed'):
  fit=[e for e in parsed if e['data'].get('stage')=='native_checkpoint_selection' and e['data'].get('phase')=='fit' and e['data'].get('supervised_rows',0)>0 and e['data'].get('completed_sequences',0)>0]
  if fit:
   assert d['last_worker']=='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
   assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==j['recipe']['consumer_sha256']
   assert json.loads(t.get_parameters()['General/recipe'])==j['recipe']
   proof=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=t.id,actual_training_verified=True,worker=d['last_worker'],consumer_sha256=j['recipe']['consumer_sha256'],recipe_sha256=j['recipe_sha256'],application_fit_evidence=fit[-3:],checkpoint_qualified=False,scientific_acceptance=False)
   (ROOT/'seed1337-real-training-progress.json').write_text(json.dumps(proof,indent=2)+'\n');result['real_training_gate']=True
 out.append(result)
output=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=out)
(ROOT/'latest-live-progress.json').write_text(json.dumps(output,indent=2,default=str)+'\n')
print(json.dumps(output,ensure_ascii=False,default=str),flush=True)
