import datetime,json
from pathlib import Path
from clearml import Task
from paired_progress import summarize_pair
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
s=Session()
def api(service,action,payload):
 r=s.send_request(service,action,json=payload);r.raise_for_status();d=r.json();assert d['meta']['result_code']==200;return d['data']
rows=[]
for taskid in ['2642a57055da45d19d817b131d84fac1','75f081a82a3a4d4eb115437c2e27e69c','7d4d3d5a5b3d4c24a8d45a10345a5a5d']:
 t=Task.get_task(task_id=taskid)
 row={'task_id':t.id,'status':str(t.status),'worker':t.data.last_worker,'last_update':str(t.data.last_update),'artifacts':list(t.artifacts)}
 if taskid=='75f081a82a3a4d4eb115437c2e27e69c':
  events=api('events','get_task_log',{'task':t.id,'batch_size':80,'order':'desc'}).get('events',[])
  row['latest_log_timestamp']=max([e['timestamp'] for e in events],default=None)
  row['structured_progress']=[];row['startup_indicators']=[]
  for e in events:
   for line in e.get('msg','').splitlines():
    try:v=json.loads(line)
    except ValueError:v=None
    if isinstance(v,dict) and any(k in v for k in ('stage','phase','event','event_type','variant','progress','prefix_parity_passed')):row['structured_progress'].append({'timestamp':e['timestamp'],'data':v})
    for marker in ['Pulling from','Pull complete','Digest: sha256:','Successfully installed','Installing collected packages','Downloading','Traceback (most recent call last):']:
     if marker in line:row['startup_indicators'].append({'timestamp':e['timestamp'],'indicator':marker});break
 if taskid=='75f081a82a3a4d4eb115437c2e27e69c':row['paired_summary']=summarize_pair(row['structured_progress'])
 rows.append(row)
workers=api('workers','get_all',{}).get('workers',[])
w=[{'id':v['id'],'task':v.get('task'),'last_activity_time':v.get('last_activity_time')} for v in workers if v['id'].startswith('10.100.34.18-A100:')]
report={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'tasks':rows,'workers':w,'scientific_acceptance':False}
(P/'replacement-latest-live.json').write_text(json.dumps(report,indent=2,default=str)+'\n');print(json.dumps(report,default=str))
