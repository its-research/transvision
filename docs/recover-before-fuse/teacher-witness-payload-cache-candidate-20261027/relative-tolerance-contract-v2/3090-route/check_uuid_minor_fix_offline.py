from pathlib import Path
import copy,json,datetime,hashlib,importlib.util
P=Path(__file__).resolve().parent;f=P/'probe_readonly_3090_uuid_minor_fix.py';sp=importlib.util.spec_from_file_location('readonly_probe_routing_only',f);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
u=[f'GPU-00000000-0000-0000-0000-{i:012d}' for i in range(8)];mapping=dict(enumerate(u));observed=[{'index':i,'uuid':u[i+4],'model':'synthetic3090'} for i in range(4)];checks=[]
def check(name,obs,host,request,accept):
 failure=None
 try:m.checked_physical_map(obs,host,request)
 except AssertionError:failure='AssertionError'
 assert (failure is None)==accept,name
 checks.append({'case':name,'expected_accepted':accept,'actual_accepted':failure is None})
check('local0to3_host4to7',observed,mapping,{4,5,6,7},True)
v=copy.deepcopy(observed)
for i,r in enumerate(v):r['index']=i+4
check('local4to7_host4to7',v,mapping,{4,5,6,7},True)
v=copy.deepcopy(observed)
for index,r in zip([2,0,3,1],v):r['index']=index
check('permuted_local_indices',v,mapping,{4,5,6,7},True)
check('host0to3_partition',[{'index':i,'uuid':u[i]} for i in range(4)],mapping,{0,1,2,3},True)
check('wrong_host_partition',observed,mapping,{0,1,2,3},False)
v=copy.deepcopy(observed);v[1]['uuid']=v[0]['uuid'];check('duplicate_visible_UUID',v,mapping,{4,5,6,7},False)
check('incomplete_global_driver_map',observed,{k:v for k,v in mapping.items() if k>=4},{4,5,6,7},False)
v=dict(mapping);v[0]=v[4];check('duplicate_global_UUID',observed,v,{4,5,6,7},False)
v=dict(mapping);v[9]=v.pop(7);check('unexpected_host_minor',observed,v,{4,5,6,7},False)
v=copy.deepcopy(observed);v[0]['uuid']='GPU-unknown';check('unmapped_visible_UUID',v,mapping,{4,5,6,7},False)
v=copy.deepcopy(observed);v[0]['uuid']=u[0];check('mixed_host_partitions',v,mapping,{4,5,6,7},False)
report={'at':datetime.datetime.now().astimezone().isoformat(),'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'checks':checks,'checks_passed':len(checks),'real_worker_retry_performed':False,'actual_host_mapping_not_yet_verified':True,'numeric_execution':False}
with (P/'uuid-minor-fix-offline-checks.json').open('x') as out:out.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({'checks_passed':len(checks),'fixed_probe_source_sha256':report['source_sha256'],'real_retry':False}))
