import sys,json,datetime,concurrent.futures
from pathlib import Path
sys.path.insert(0,'/private/tmp/teacher1337-review.AgSNcx3c')
from client import api,token
root=Path('/Volumes/Data/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher2027-clearml-admission-20261125/live-20261125T094220Z')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(name,endpoint,body):
 start=now()
 try:
  d=api(endpoint,body,token)
  (root/(name+'.json')).write_text(json.dumps({'started_at_utc':start,'finished_at_utc':now(),'endpoint':endpoint,'request':body,'data':d},ensure_ascii=False,indent=2)+'\n')
  if name=='workers': out=[{'id':w['id'],'ip':w.get('ip'),'heartbeat':w.get('last_report_time'),'queues':[q.get('id') for q in w.get('queues',[])],'task':w.get('task')} for w in d['workers']]
  elif name=='queues':out=[{'id':q['id'],'name':q['name'],'entries':q.get('entries',[])} for q in d['queues']]
  else:out=[{'id':t['id'],'name':t.get('name'),'status':t.get('status'),'created':t.get('created'),'last_update':t.get('last_update'),'last_worker':t.get('last_worker'),'queue':t.get('execution',{}).get('queue'),'artifact_keys':[a.get('key') for a in t.get('execution',{}).get('artifacts',[])]} for t in d.get('tasks',[])]
  print(name,json.dumps(out,ensure_ascii=False),flush=True)
  return d
 except Exception as e:
  (root/(name+'.failure.json')).write_text(json.dumps({'started_at_utc':start,'finished_at_utc':now(),'error':str(e)},ensure_ascii=False,indent=2));print(name,'ERROR',str(e),flush=True)
fields=['id','name','status','status_reason','project','parent','created','started','completed','last_update','last_worker','last_worker_report','container','execution.queue','execution.artifacts']
qs=[('workers','workers.get_all',{}),('queues','queues.get_all',{}),('teacher2027-current','tasks.get_all',{'project':['554cc570cfe54f82acbc0577e4f74212','8b764cc64f514cf3bafabc4db763c038'],'name':'teacher2027','page_size':100,'order_by':['-created'],'only_fields':fields}),('teacher2027-direct-children','tasks.get_all',{'parent':['ee2b5167a542488e91292b7c68c47b8c','98b1b028defb433a947781c9b0b0c59f'],'page_size':100,'order_by':['-created'],'only_fields':fields})]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda q:run(*q),qs))
