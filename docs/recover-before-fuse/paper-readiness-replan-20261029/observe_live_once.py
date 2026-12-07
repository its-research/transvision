"""Bounded read-only ClearML/SSH observation. No dispatch or experiment writes."""
from pathlib import Path
import datetime,json,os,subprocess,time
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
NOW=datetime.datetime.now(datetime.timezone.utc)
BJT=datetime.timezone(datetime.timedelta(hours=8))
def api(service,action,body):
 r=Session().send_request(service,action,json=body);r.raise_for_status();j=r.json()
 assert j['meta']['result_code']==200
 return j['data']
def stamp(t):return t.astimezone(BJT).isoformat() if t else None
def records(message):
 dec=json.JSONDecoder();pos=0
 while True:
  start=message.find('{',pos)
  if start<0:return
  try:v,end=dec.raw_decode(message[start:]);pos=start+end
  except (ValueError,TypeError):pos=start+1;continue
  if isinstance(v,dict):yield v
out={'at':stamp(NOW),'read_only':True,'new_numeric_acceptance':False,'tasks':{},'errors':[]}
ids={'teacher3407':'8c007e2ab4a84fc0985ddbf0cfedf94b','A100_whole_current':'f445ea5c48594506ad227cc34ed8e37d','A100_rear_current':'92a82e0782c1499987fb9e9fcbbea248','SparseCoop_boundary':'b102d97a7f324f06a3f7de7cd44fedb3','V2V_unit5':'d730774aadd849879a2f3e8244f87f2b'}
for label,tid in ids.items():
 try:
  t=Task.get_task(task_id=tid);t.reload();d=t.data
  row={'id':tid,'status':str(t.status),'worker':d.last_worker,'platform_started':str(d.started),'platform_completed':str(d.completed),'artifacts':[{ 'name':k,'bytes':a.size,'sha256':a.hash} for k,a in t.artifacts.items()]}
  if d.started:row['platform_wall_seconds']=((d.completed or NOW)-d.started).total_seconds()
  if label=='teacher3407':
   ev=api('events','get_task_log',{'task':tid,'batch_size':650,'order':'desc'}).get('events',[])
   rows=[]
   for e in ev:
    for v in records(e.get('msg','')):rows.append({'timestamp':e.get('timestamp'),'data':v})
   rows.sort(key=lambda x:x['timestamp'] or 0);row['structured']=rows
   cp={};progress=[]
   for r in rows:
    v=r['data']
    if v.get('phase')=='sequence_independent_running':cp.setdefault(v.get('sequence'),[]).append(r)
    else:progress.append(r)
   row['latest_progress_records']=progress[-20:]
   row['per_sequence_CPU']={}
   for seq,rs in cp.items():
    a,b=rs[-2:] if len(rs)>1 else (rs[0],rs[0]);av,bv=a['data'],b['data']
    row['per_sequence_CPU'][seq]={'observed_at_ms':b['timestamp'],'CPU_seconds':bv.get('CPU_seconds'),'CPU_delta_seconds':bv['CPU_seconds']-av['CPU_seconds'],'delta_wall_seconds':bv['wall_seconds']-av['wall_seconds'],'numeric_wall_seconds':bv['wall_seconds'],'last_production_epoch':bv.get('last_log_write_epoch')}
  out['tasks'][label]=row
 except Exception as e:out['errors'].append({'label':label,'error':repr(e)})
try:
 workers=api('workers','get_all',{})['workers']
 out['workers']=[{k:w.get(k) for k in ('id','task','last_activity_time','queues','register_time')} for w in workers if any(s in w['id'] for s in ('A100','34.27-3090','ubuntu26-2','5090'))]
except Exception as e:out['errors'].append({'label':'workers','error':repr(e)})
remote=r'''
from pathlib import Path
import datetime,json,subprocess,time
name='rbf-original1337-retry0010-cache-numeric-20261028-numeric'
j=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
assert j['Id']=='d53431ffb8229e7fbbb9c5c7daf8b4ef26b59ccd8e97a580285bfbf80ffc0791'
s=j['State'];t=time.time();r={'observed_at_epoch':t,'container_ID':j['Id'],'state':s,'CPU_seconds':None,'CPU_read_error':None}
if s['Running']:
 try:
  cg=Path('/proc/%d/cgroup'%s['Pid']).read_text().strip().split(':')[-1]
  vals=dict(x.split() for x in (Path('/sys/fs/cgroup')/cg.lstrip('/')/'cpu.stat').read_text().splitlines());r['CPU_seconds']=int(vals['usage_usec'])/1e6
 except Exception as e:r['CPU_read_error']=repr(e)
start=datetime.datetime.fromisoformat(s['StartedAt'][:26]+'+00:00').timestamp()
end=t if s['Running'] else datetime.datetime.fromisoformat(s['FinishedAt'][:26]+'+00:00').timestamp();r['wall_seconds']=end-start
logs=subprocess.run(['docker','logs','--tail','160',name],capture_output=True,text=True)
rows=[]
for line in (logs.stdout+'\n'+logs.stderr).splitlines():
 try:v=json.loads(line)
 except ValueError:continue
 if isinstance(v,dict) and ('completed_events' in v or 'stage' in v):rows.append(v)
r['latest_progress']=rows[-1] if rows else None;r['recent_progress']=rows[-5:]
p=Path('/home/lbin/rbf-original1337-retry0010-cache-numeric-20261028/output/verification/terminal.json')
r['terminal']=json.loads(p.read_text()) if p.is_file() else None
print(json.dumps(r))
'''
try:
 s=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=remote,text=True,capture_output=True,timeout=40)
 if s.returncode:raise RuntimeError(s.stderr[-700:])
 r=json.loads(s.stdout)
 prior=json.loads((P.parent/'SparseCoop-lossless-loader-candidate-20261029/parallel-0010-observation-20261029T090909.json').read_text())
 if r['CPU_seconds'] is not None and prior['CPU_seconds'] is not None:
  r['CPU_delta_seconds']=r['CPU_seconds']-prior['CPU_seconds'];r['CPU_delta_wall_seconds']=r['observed_at_epoch']-prior['observed_at_epoch'];r['CPU_prior_observation_epoch']=prior['observed_at_epoch']
 out['112_0010']=r
except Exception as e:out['errors'].append({'label':'112_0010','error':repr(e)})
f=P/('live-'+NOW.astimezone(BJT).strftime('%Y%m%dT%H%M%S')+'.json')
with f.open('x') as stream:json.dump(out,stream,indent=2);stream.write('\n')
compact={k:v for k,v in out.items() if k!='tasks'}
compact['tasks']={k:{a:b for a,b in v.items() if a!='structured'} for k,v in out['tasks'].items()}
print(json.dumps({'record':str(f),'summary':compact},ensure_ascii=False))
