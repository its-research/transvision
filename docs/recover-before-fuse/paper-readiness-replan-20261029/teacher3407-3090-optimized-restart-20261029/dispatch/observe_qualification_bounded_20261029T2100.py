"""Bounded read-only qualification monitor. No artifact collection or task writes."""
from pathlib import Path
import datetime,hashlib,json,os,time
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
from clearml import Task
from clearml.backend_api.session import Session
D=Path(__file__).resolve().parent
TID='7e68c2d8dffe44dea5e14537a0c9f391'
BJT=datetime.timezone(datetime.timedelta(hours=8))
START=time.monotonic();DEADLINE=START+400

def records(msg):
 dec=json.JSONDecoder();pos=0
 while True:
  n=msg.find('{',pos)
  if n<0:return
  try:v,k=dec.raw_decode(msg[n:]);pos=n+k
  except ValueError:pos=n+1;continue
  if isinstance(v,dict):yield v

def stamp(x):return x.astimezone(BJT).isoformat() if x else None
for index in range(5):
 now=datetime.datetime.now(datetime.timezone.utc)
 out={'observed_at':stamp(now),'task_id':TID,'read_only':True,'monitor_sample':index,'monitor_elapsed_seconds':time.monotonic()-START,'numerical_execution_by_monitor':False,'remote_task_mutations':False,'artifact_downloads':False,'errors':[]}
 try:
  t=Task.get_task(task_id=TID);t.reload();d=t.data
  out.update(status=str(t.status),worker=d.last_worker,platform_started=stamp(d.started),platform_completed=stamp(d.completed),status_message=d.status_message,platform_wall_seconds=((d.completed or now)-d.started).total_seconds() if d.started else None,artifacts={k:{'bytes':a.size,'sha256':a.hash} for k,a in t.artifacts.items()})
  r=Session().send_request('events','get_task_log',json={'task':TID,'batch_size':300,'order':'desc'});r.raise_for_status();j=r.json();assert j['meta']['result_code']==200
  out['events']=j['data'].get('events',[])
  structured=[]
  for e in out['events']:
   for v in records(e.get('msg','')):structured.append({'timestamp':e.get('timestamp'),'record':v})
  structured.sort(key=lambda x:x['timestamp'] or 0)
  out['structured']=structured
  out['latest_phases']=structured[-12:]
  out['numeric_starts']=[x for x in structured if x['record'].get('phase')=='sequence_numeric_begin']
  out['CPU_samples']=[x for x in structured if x['record'].get('phase')=='sequence_CPU_sample'][-6:]
  if out['numeric_starts']:out['current_stage']='numeric_or_subprocess_started; inspect sequence label'
  elif any('sequence_download_' in x['record'].get('phase','') for x in structured):out['current_stage']='input_download_or_readback'
  else:out['current_stage']='container_initialization_or_bootstrap_without_numeric_start_evidence'
  out['latest_log_time']=max((e.get('timestamp',0) for e in out['events']),default=None)
  out['latest_log_tail']=[e.get('msg','')[-1600:] for e in out['events'][:3]]
 except Exception as exc:out['errors'].append(repr(exc))
 out['collection_finished_at']=datetime.datetime.now(BJT).isoformat()
 f=D/('linux-bounded-observation-'+now.astimezone(BJT).strftime('%Y%m%dT%H%M%S')+'.json')
 with f.open('x') as stream:json.dump(out,stream,ensure_ascii=False,indent=2);stream.write('\n')
 print(json.dumps({'record':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'status':out.get('status'),'worker':out.get('worker'),'platform_wall_seconds':out.get('platform_wall_seconds'),'current_stage':out.get('current_stage'),'artifacts':out.get('artifacts'),'latest_phases':out.get('latest_phases'),'CPU_samples':out.get('CPU_samples'),'latest_log_tail':out.get('latest_log_tail'),'errors':out['errors']},ensure_ascii=False),flush=True)
 if out.get('status') in ('completed','failed','stopped','closed','published') or out['errors']:break
 next_at=START+(index+1)*90
 if next_at>DEADLINE:break
 while time.monotonic()<next_at:time.sleep(min(30,next_at-time.monotonic()))
