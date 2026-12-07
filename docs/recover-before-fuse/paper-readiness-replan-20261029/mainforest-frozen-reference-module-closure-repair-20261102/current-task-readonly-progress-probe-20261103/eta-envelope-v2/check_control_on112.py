from pathlib import Path
import ast,json,datetime,hashlib,copy
p=Path(__file__).parent;t=ast.parse((p/'dispatch_once.py').read_bytes());c=ast.parse((p/'collect_once.py').read_bytes());compile(t,'dispatcher','exec');compile(c,'collector','exec')
ns={'datetime':datetime};names={'TARGET','WORKER','QUEUE','GROUPS','EIGHT','SOURCE_SHA'}
nodes=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in ('authority','gate') or isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id in names for z in n.targets)]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual guards only','exec'),ns)
g={'approved':True,'scope':'mainforest_abaf_ETA_envelope_v2_CPU_readonly_progress_once','target_task':ns['TARGET'],'source_SHA256':ns['SOURCE_SHA'],'source_bytes':4890,'maximum_attempts':1,'automatic_retry':False,'publish_script_API':'http://10.100.35.118:8008','result_destination':'http://10.100.34.118:8081','CPU_only_physical_overlap_exception':False,'GPU_calls_allowed':False,'host_PID_or_process_memory_read_allowed':False,'database_or_model_body_read_allowed':False};ns['authority'](g);checks=['exact grant accepted']
for k,v in [('approved',False),('scope','old6291'),('target_task','old'),('source_SHA256','0'*64),('source_bytes',4889),('maximum_attempts',True),('maximum_attempts',2),('automatic_retry',True),('publish_script_API','http://wrong'),('result_destination','http://wrong'),('CPU_only_physical_overlap_exception',True),('GPU_calls_allowed',True),('host_PID_or_process_memory_read_allowed',True),('database_or_model_body_read_allowed',True)]:
 bad=dict(g);bad[k]=v
 try:ns['authority'](bad)
 except (AssertionError,KeyError):checks.append('grant rejects '+k+'='+str(v))
 else:raise AssertionError(k)
now=datetime.datetime(2026,11,3,tzinfo=datetime.timezone.utc);groups=sorted(ns['GROUPS']);rows=[{'id':w,'task':None,'last_activity_time':now.isoformat(),'queues':[{'id':ns['QUEUE']}]} for w in groups];rows[1]['task']={'id':ns['TARGET']};rows.append({'id':ns['EIGHT'],'task':None,'last_activity_time':now.isoformat(),'queues':[]});ns['gate'](rows,{'entries':[]},now);checks.append('free nonoverlap four-card group accepted')
bads=[]
x=copy.deepcopy(rows);x[0]['task']='occupied';bads.append(('all_four_card_groups_busy',x,{}))
x=copy.deepcopy(rows);x[2]['task']='eight';bads.append(('eight_card_busy',x,{}))
x=copy.deepcopy(rows);x[0]['last_activity_time']='2026-11-02T00:00:00+00:00';bads.append(('stale',x,{}))
x=copy.deepcopy(rows);x[0]['queues']=[];bads.append(('changed_queue',x,{}))
x=copy.deepcopy(rows);x.append(dict(x[0],id='10.100.34.18-A100:gpu0,1'));bads.append(('unknown_A100_worker',x,{}))
bads.append(('nonempty_queue',rows,{'entries':['queued']}))
for name,rs,q in bads:
 try:ns['gate'](rs,q,now)
 except AssertionError:checks.append('routing rejects '+name)
 else:raise AssertionError(name)
remote=next(n.value.value for n in c.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='REMOTE' for z in n.targets));compile(remote,'collector worker program','exec');assert 'NoRedirect' in remote and '9a2d7f57b2f4cfc0a9b773a90cd49093bc6fd9f42f607932a1df4c59d281ba97' in remote;checks.append('Linux HTTP/source/receipt program compiles with exact probe pin')
proof={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':checks,'count':len(checks),'source_SHA256':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('probe.py','dispatch_once.py','collect_once.py')},'actual_authority_or_Task_or_HTTP_collection_executed':False,'synthetic_guards_and_compilation_only':True};(p/'control-software-checks.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
