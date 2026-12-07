"""Pure guard tests only; no actual API or diagnostic launch."""
from pathlib import Path
import importlib.util,datetime,copy,json,hashlib
h=Path(__file__).absolute().parent
# Do not require/import SDK to test pure guard functions.
import ast
raw=(h/'dispatch_once.py').read_bytes();tree=ast.parse(raw);body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['authority','gate']]
ns=dict(TARGET='6291e52825e245a08c9a113fd80d1707',WORKER='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7',QUEUE='b4848a934ecc4aa6b48a80e6fc8ec602',SOURCE_SHA='c652f5aaeaa2bc4d4498bc5e9bfec9d0a272e945a0c4802950423b3af1c8a552',datetime=datetime)
exec(compile(ast.Module(body=body,type_ignores=[]),'pure-dispatch-guards','exec'),ns)
g=dict(approved=True,scope='mainforest6291_failed_rank_error_CPU_readonly_once',target_task=ns['TARGET'],source_SHA256=ns['SOURCE_SHA'],source_bytes=5675,maximum_attempts=1,automatic_retry=False,publish_script_API='http://10.100.35.118:8008',result_destination='http://10.100.34.118:8081',CPU_only_physical_overlap_exception=True,GPU_calls_allowed=False,host_PID_or_process_memory_read_allowed=False,database_or_model_body_read_allowed=False,failed_rank_stderr_contents_allowed=True,failed_ranks=[1,3,4],maximum_stderr_bytes_per_rank=16384)
ns['authority'](g);checks=['pure synthetic matching authority; not a real grant']
for key,value in [('failed_rank_stderr_contents_allowed',False),('failed_ranks',[1,2,3,4]),('maximum_stderr_bytes_per_rank',32768),('approved',False),('scope','wrong'),('target_task','wrong'),('source_SHA256','0'*64),('source_bytes',1),('maximum_attempts',True),('maximum_attempts',2),('automatic_retry',True),('publish_script_API','other'),('result_destination','other'),('CPU_only_physical_overlap_exception',False),('GPU_calls_allowed',True),('host_PID_or_process_memory_read_allowed',True),('database_or_model_body_read_allowed',True)]:
 bad=dict(g);bad[key]=value
 try:ns['authority'](bad)
 except AssertionError:checks.append('authority rejects '+key+':'+str(value))
 else:raise AssertionError('bad authority accepted')
now=datetime.datetime.now(datetime.timezone.utc);worker=dict(id=ns['WORKER'],task=None,last_activity_time=now.isoformat(),queues=[{'id':ns['QUEUE']}]);workers=[worker,dict(id='10.100.34.18-A100:gpu0,1,2,3',task={'id':ns['TARGET']})]
ns['gate'](workers,{},now);checks.append('specific synthetic CPU-only overlap accepted under separate authority')
cases=[([],{}),([dict(worker,task={'id':'other'})],{}),([dict(worker,last_activity_time=(now-datetime.timedelta(seconds=181)).isoformat())],{}),([dict(worker,last_activity_time=(now+datetime.timedelta(seconds=1)).isoformat())],{}),([worker],{'entries':[{'task':'other'}]}),([worker,dict(id='foreign-consumer',queues=[{'id':ns['QUEUE']}])],{})]
for i,(rows,q) in enumerate(cases):
 try:ns['gate'](rows,q,now)
 except AssertionError:checks.append('reject missing/busy/stale/future/queued/foreign '+str(i))
 else:raise AssertionError('bad worker gate accepted')
result=dict(checks=checks,count=len(checks),dispatcher_SHA256=hashlib.sha256(raw).hexdigest(),actual_API_calls=0,actual_task_creations=0,actual_target_reads=0)
(h/'dispatch-software-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
