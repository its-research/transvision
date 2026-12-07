"""Bounded metadata-only ClearML refresh; no experiment or source mutation."""
from pathlib import Path
import json,datetime
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent
def request(service,action,body):
 r=Session().send_request(service,action,json=body);r.raise_for_status();return r.json()['data']
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
result=dict(at=now.isoformat(),tasks={},workers=[],new_numerical_acceptance=False)
for name,tid in dict(teacher3407='18abed2123c14d63ac411ec7ea6ba611',A100_whole='f445ea5c48594506ad227cc34ed8e37d',A100_rear='92a82e0782c1499987fb9e9fcbbea248').items():
 task=request('tasks','get_by_id',dict(task=tid))['task']
 row={k:task.get(k) for k in ['id','status','started','completed','last_worker','last_iteration','last_update']}
 row['registered_artifacts']=[dict(key=a.get('key'),size=a.get('content_size'),hash=a.get('hash')) for a in task.get('execution',{}).get('artifacts',[])]
 if name=='teacher3407':
  events=request('events','get_task_log',dict(task=tid,batch_size=80,order='desc')).get('events',[])
  row['recent_log_records']=[dict(timestamp=e.get('timestamp'),message=e.get('msg','')) for e in reversed(events)]
 result['tasks'][name]=row
for w in request('workers','get_all',{})['workers']:
 if any(x in w['id'] for x in ['A100','34.27-3090','ubuntu26-2']):result['workers'].append({k:w.get(k) for k in ['id','task','last_activity_time']})
out=D/('bounded-API-refresh-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
with out.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(dict(record=str(out),at=result['at'],tasks={k:{x:y for x,y in v.items() if x not in ['registered_artifacts','recent_log_records']} for k,v in result['tasks'].items()},teacher_registered_artifacts=len(result['tasks']['teacher3407']['registered_artifacts']),teacher_recent_logs=result['tasks']['teacher3407'].get('recent_log_records',[])[-4:],workers=result['workers'])))
