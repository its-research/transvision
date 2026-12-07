from pathlib import Path
import ast,json,hashlib,copy
root=Path(__file__).absolute().parent
controller=root/'dispatch_terminal_collection_once.py';tree=ast.parse(controller.read_bytes())
names={'BOOTSTRAP','ENTRY','JOB_SHA','API','FILES'};nodes=[]
for n in tree.body:
 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets):nodes.append(n)
 if isinstance(n,ast.FunctionDef) and n.name=='authority':nodes.append(n)
ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<collection-authority>','exec'),ns)
grant=dict(approved=True,scope='mainforest2027_reference_alias_dependency_first_full46_retry_once',previous_failed_task='6291e52825e245a08c9a113fd80d1707',bootstrap_SHA256=ns['BOOTSTRAP'],job_package_SHA256=ns['JOB_SHA'],terminal_collection_approved=True,collection_entry_SHA256=ns['ENTRY'],collection_maximum_attempts=1,maximum_attempts=1,automatic_retry=False,source_code_API=ns['API'],artifact_files_host=ns['FILES'],sequences=46,events=7445,factor_rows=225177,reuse6_fresh40=True,semantic_tolerance=[1e-8,1e-8],factor_tolerance=[1e-4,1e-4],preserve_live_tasks=True,original_namespace_unchanged=True)
ns['authority'](grant);checks=['matching synthetic full retry and separate collection scope accepted; no actual permission']
badvalues=[('approved',False),('scope','other'),('previous_failed_task','other'),('bootstrap_SHA256','0'*64),('job_package_SHA256','0'*64),('terminal_collection_approved',False),('collection_entry_SHA256','0'*64),('collection_maximum_attempts',True),('collection_maximum_attempts',2),('automatic_retry',True),('source_code_API','http://other'),('artifact_files_host','http://other'),('sequences',45),('events',7444),('factor_rows',225176),('reuse6_fresh40',False),('semantic_tolerance',[1e-7,1e-7]),('factor_tolerance',[1e-3,1e-3]),('preserve_live_tasks',False)]
for k,v in badvalues:
 bad=copy.deepcopy(grant);bad[k]=v
 try:ns['authority'](bad)
 except AssertionError:checks.append('reject collection controller '+k+':'+str(v))
 else:raise AssertionError('bad grant accepted '+k)
production=root/'dispatch_reference_alias_full46_once.py';ptree=ast.parse(production.read_bytes())
asserts=[n for n in ptree.body if isinstance(n,ast.Assert) and any(isinstance(x,ast.Name) and x.id=='grant' for x in ast.walk(n))]
def production_authority(g):exec(compile(ast.Module(body=asserts,type_ignores=[]),'<production-authority>','exec'),dict(grant=g))
production_authority(grant);checks.append('actual production dispatcher grant assertions accept matching synthetic scope')
for k,v in badvalues:
 bad=copy.deepcopy(grant);bad[k]=v
 try:production_authority(bad)
 except AssertionError:checks.append('reject production controller '+k+':'+str(v))
 else:raise AssertionError('production bypass accepted '+k)
code=controller.read_text()
for fragment in ["assert Session.get_api_server_host().rstrip('/')==API",'waiting_for_same_producer_terminal','observed=routing_on112(',"for queue in (Q4,Q8)","assert not REC.exists()",'actual_runtime_resource_admitted=False',"task.data.to_dict()['container']==parent.data.to_dict()['container']",'sha_remote(H/\'collection_task_entry.py\')==ENTRY']:
 assert fragment in code;checks.append('retained controller boundary '+fragment)
assert code.index("if str(source.status) not in")<code.index('Task.clone(') and code.index('observed=routing_on112(')<code.index('Task.clone(');checks.append('terminal wait and physical ownership before Task creation')
assert all(x not in code for x in ['import hashlib','import tarfile','import numpy','task.upload_artifact']);checks.append('Mac controller no hashing/archive/numeric/payload upload')
for t in (tree,ptree):
 for n in ast.walk(t):
  if isinstance(n,ast.Import):assert not any(a.name.split('.')[0] in {'hashlib','tarfile','numpy','torch','importlib'} for a in n.names)
  if isinstance(n,ast.ImportFrom):assert (n.module or '').split('.')[0] not in {'hashlib','tarfile','numpy','torch','importlib'}
checks.append('both Mac SDK controllers have no local experimental/hash/archive module imports')
for f in (controller,production):compile(f.read_bytes(),str(f),'exec')
report=dict(checks=checks,count=len(checks),controller_bytes=controller.stat().st_size,controller_SHA256=hashlib.sha256(controller.read_bytes()).hexdigest(),production_dispatcher_SHA256=hashlib.sha256(production.read_bytes()).hexdigest(),collection_entry_SHA256=ns['ENTRY'],actual_Task_created=False,actual_collection=False,actual_publication=False,actual_runtime_admission=False,full46_accepted=False)
(root/'collection-dispatch-software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
