"""One bounded, read-only ClearML resource observation; never schedules work."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,signal,time
from clearml.backend_api.session import Session
ROOT=Path(__file__).resolve().parent
HOST='10.100.34.27-3090'
OLD='8c007e2ab4a84fc0985ddbf0cfedf94b'
TZ=datetime.timezone(datetime.timedelta(hours=8))
workers=[HOST+':gpu'+indices for indices in ('0,1,2,3,4,5,6,7','0,1,2,3','4,5,6,7')]
allowed={('workers','get_all'),('workers','get_stats'),('queues','get_by_id'),('tasks','get_all')}

def main():
 signal.alarm(180)
 start=datetime.datetime.now(TZ);unix=time.time();session=Session()
 def read(service,action,payload):
  assert (service,action) in allowed
  began=datetime.datetime.now(TZ).isoformat();response=session.send_request(service,action,json=payload);response.raise_for_status();body=response.json()
  assert body['meta']['result_code']==200,body['meta']
  return dict(started_at=began,completed_at=datetime.datetime.now(TZ).isoformat(),service=service,action=action,query=payload,data=body['data'])
 jobs={
 'workers':('workers','get_all',{'last_seen':120}),
 'stats':('workers','get_stats',dict(from_date=unix-600,to_date=unix,interval=60,worker_ids=workers,split_by_variant=True,items=[dict(key=k,category=c) for k,c in [('memory_free','min'),('memory_used','max'),('disk_free_home','min'),('disk_free_temp','min'),('cpu_usage','avg'),('gpu_usage','avg'),('gpu_memory_used','max')]])),
 'whole_queue':('queues','get_by_id',{'queue':'f599c282a8a848d1a0c8d47519a679c3'}),
 'four_queue':('queues','get_by_id',{'queue':'a42b106a00ce4ac09a42454df7541e89'}),
 'old_task':('tasks','get_all',dict(id=[OLD],only_fields=['id','name','status','started','completed','last_update','last_worker','execution.queue'],page_size=10)),
 }
 result=dict(kind='teacher3407_3090_pre_replacement_readonly_resource_observation_v1',observed_at=start.isoformat(),read_only=True,SSH_used=False,probe_submitted=False,task_mutations=False,new_numeric_execution=False,results={},errors={})
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
  pending={pool.submit(read,*value):name for name,value in jobs.items()}
  for future in concurrent.futures.as_completed(pending):
   name=pending[future]
   try:result['results'][name]=future.result()
   except Exception as error:result['errors'][name]=dict(type=type(error).__name__,message=str(error))
 if 'workers' in result['results']:
  result['results']['workers']['data']['workers']=[w for w in result['results']['workers']['data'].get('workers',[]) if w['id'].startswith(HOST+':gpu')]
 result['finished_at']=datetime.datetime.now(TZ).isoformat()
 folder=ROOT/('3090-resource-risk-'+start.strftime('%Y%m%dT%H%M%S'));folder.mkdir()
 output=folder/'platform-readonly.json';output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(path=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),errors=result['errors'])))
 print(json.dumps({key:value['data'] for key,value in result['results'].items() if key!='stats'},ensure_ascii=False))
 print(json.dumps(result['results'].get('stats',{}).get('data',{}),ensure_ascii=False)[:14000])
 signal.alarm(0)
if __name__=='__main__':main()
