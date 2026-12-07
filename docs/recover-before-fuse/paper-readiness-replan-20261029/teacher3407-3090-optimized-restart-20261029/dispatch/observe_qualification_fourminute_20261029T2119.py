"""Six bounded read-only samples, four-minute spacing; no collector or mutations."""
from pathlib import Path
import datetime,hashlib,json,os,time
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
from clearml import Task
from clearml.backend_api.session import Session
D=Path(__file__).resolve().parent;TID='7e68c2d8dffe44dea5e14537a0c9f391';BJT=datetime.timezone(datetime.timedelta(hours=8));START=time.monotonic()

def records(msg):
 dec=json.JSONDecoder();pos=0
 while True:
  n=msg.find('{',pos)
  if n<0:return
  try:v,k=dec.raw_decode(msg[n:]);pos=n+k
  except ValueError:pos=n+1;continue
  if isinstance(v,dict):yield v

def structured(js):
 rows=[]
 for e in js.get('events',js.get('logs',{}).get('events',[])):
  for v in records(e.get('msg','')):rows.append({'platform_timestamp':e.get('timestamp'),'record':v})
 return rows

def numeric(rows):
 out=[]
 for x in rows:
  r=x['record'];c=r.get('child_record') or {}
  if r.get('phase')=='sequence_internal_progress' and c.get('mode') in ('baseline','candidate') and c.get('phase') in ('numeric','trajectory') and c.get('at'):
   out.append(c)
 return sorted(out,key=lambda x:datetime.datetime.fromisoformat(x['at']))

def phases(points):
 out={}
 for c in points:
  key=c['mode']+'/'+c['phase'];row=out.setdefault(key,{})
  row['latest_record']=c
  if c.get('status')=='begin':row['begin_BJT']=c['at']
  if c.get('labels') is not None:row['last_emitted_label_count']=c['labels'];row['last_label_record_BJT']=c['at']
  if 'CPU_seconds' in c and 'wall_seconds' in c:row['latest_numerical_CPU_record']=c
  if c.get('status')=='complete':
   row['complete']=True;row['completion_BJT']=c['at'];row['labels_at_complete']=17307;row['complete_label_basis']='Frozen pair requires result labels == counted labels ==17307 before emitting complete'
 return out

base=D/'linux-observation-20261029T211812.json';prior_points=numeric(structured(json.loads(base.read_text())));all_points={json.dumps(x,sort_keys=True):x for x in prior_points};prior=phases(prior_points)
for i in range(6):
 now=datetime.datetime.now(datetime.timezone.utc)
 out={'observed_at':now.astimezone(BJT).isoformat(),'task_id':TID,'read_only':True,'sample_index':i,'spacing_seconds':240,'max_samples':6,'CPU_scope':'Only nested numerical child_record CPU used for numeric claims; paired driver CPU kept separate','artifact_downloads':False,'experiment_mutations':[],'errors':[]}
 try:
  t=Task.get_task(task_id=TID);t.reload();d=t.data
  out.update(status=str(t.status),worker=d.last_worker,platform_started=str(d.started),platform_completed=str(d.completed),platform_wall_seconds=((d.completed or now)-d.started).total_seconds() if d.started else None,artifacts={k:{'bytes':a.size,'sha256':a.hash} for k,a in t.artifacts.items()})
  resp=Session().send_request('events','get_task_log',json={'task':TID,'batch_size':400,'order':'desc'});resp.raise_for_status();js=resp.json();assert js['meta']['result_code']==200
  out['events']=js['data'].get('events',[]);ss=structured(out)
  for x in numeric(ss):all_points[json.dumps(x,sort_keys=True)]=x
  points=sorted(all_points.values(),key=lambda x:datetime.datetime.fromisoformat(x['at']));current=phases(points)
  out['numerical_points_sorted_by_child_time']=points;out['phase_summary']=current;out['latest_numeric_record']=points[-1] if points else None
  out['numerical_CPU_deltas']={}
  for key,row in current.items():
   old=prior.get(key,{}).get('latest_numerical_CPU_record');new=row.get('latest_numerical_CPU_record')
   if old and new and old['at']!=new['at']:
    dc=new['CPU_seconds']-old['CPU_seconds'];dw=new['wall_seconds']-old['wall_seconds']
    out['numerical_CPU_deltas'][key]={'from_BJT':old['at'],'to_BJT':new['at'],'CPU_delta_seconds':dc,'wall_delta_seconds':dw,'cores_equivalent':dc/dw if dw>0 else None,'from_labels':old.get('labels'),'to_labels':new.get('labels'),'last_completed_labels':row.get('labels_at_complete')}
  prior=current
  out['controller_samples']=[x for x in ss if x['record'].get('phase')=='sequence_CPU_sample' and x['record'].get('sequence')=='paired0087'][-2:]
  out['actual_entry_starts']=[x for x in ss if x['record'].get('phase')=='sequence_numeric_begin' and x['record'].get('sequence')=='0087']
  out['latest_structured_records']=sorted(ss,key=lambda x:x['platform_timestamp'] or 0)[-10:]
  out['latest_log_timestamp_ms']=max((e.get('timestamp',0) for e in out['events']),default=None)
  if out.get('status') in ('completed','failed','stopped'):out['terminal_log_tail']=[e.get('msg','')[-2000:] for e in out['events'][:8]]
 except Exception as exc:out['errors'].append(repr(exc))
 out['collection_finished_at']=datetime.datetime.now(BJT).isoformat()
 f=D/('linux-fourminute-observation-'+now.astimezone(BJT).strftime('%Y%m%dT%H%M%S')+'.json')
 with f.open('x') as s:json.dump(out,s,ensure_ascii=False,indent=2);s.write('\n')
 print(json.dumps({'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'at':out['observed_at'],'status':out.get('status'),'platform_wall_seconds':out.get('platform_wall_seconds'),'artifacts':out.get('artifacts'),'latest_numeric_record':out.get('latest_numeric_record'),'phase_summary':out.get('phase_summary'),'numerical_CPU_deltas':out.get('numerical_CPU_deltas'),'actual_entry_starts':out.get('actual_entry_starts'),'terminal_log_tail':out.get('terminal_log_tail'),'errors':out['errors']},ensure_ascii=False),flush=True)
 if out.get('status') in ('completed','failed','stopped','closed','published') or out['errors']:break
 if i==5:break
 next_at=START+(i+1)*240
 while time.monotonic()<next_at:time.sleep(min(30,next_at-time.monotonic()))
