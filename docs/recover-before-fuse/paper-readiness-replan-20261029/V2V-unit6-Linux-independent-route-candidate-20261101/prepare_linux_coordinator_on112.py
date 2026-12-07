"""Generate and check Linux orchestration from frozen unit6 source, on112 only."""
from pathlib import Path
import base64,json,subprocess,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import ast,hashlib,json,base64,datetime
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');B=Path('/Volumes/Data/test/recover-before-fuse');base=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029';U=base/'V2V-unit6-held-original-complete-preparation-20261030';L=base/'V2V-unit6-Linux-independent-route-candidate-20261101'
old=U/'run_complete_unit6_six_checks.py';raw=old.read_bytes();pin='d4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211';assert hashlib.sha256(raw).hexdigest()==pin
source=raw.decode();route_sha=hashlib.sha256((L/'route-source-pins.json').read_bytes()).hexdigest()
def replace(a,b):
 global source
 assert source.count(a)==1,(a,source.count(a));source=source.replace(a,b)
replace("P=Path(__file__).resolve().parent", "P=Path(__file__).resolve().parent\nU=P.parent/'V2V-unit6-held-original-complete-preparation-20261030'\nROUTE=P/'route-source-pins.json'\nROUTE_SHA="+repr(route_sha)+"\nORIGINAL_COORDINATOR_SHA="+repr(pin))
begin=source.index('def source_preflight():');end=source.index('\ndef main():',begin)
preflight="""def source_preflight():
 assert sys.platform=='linux' and not sys.flags.optimize and sha(DRIVER)==DRIVER_SHA
 assert sha(U/'run_complete_unit6_six_checks.py')==ORIGINAL_COORDINATOR_SHA
 m=load('unchanged_original_case_binding',DRIVER);m.require_frozen_inputs();u,ck,source,binding,case=m.select_case(6)
 assert (u['seed'],u['events'],u['expected_original_factor_rows'])==(1337,304,38754)
 q=load('explicit_Linux_qualified_cache_adapter',P/'qualified_query_cache_linux_entry.py')
 q.validate_complete_qualification(ROUTE,ROUTE_SHA)
 from runtime_readonly import inspect_numpy_blas
 import numpy
 inspect_numpy_blas(numpy)
 return m,u,ck,source,binding,case,q
"""
source=source[:begin]+preflight+source[end:]
replace("auth['independent_pipeline_sha256']==sha(__file__) and auth['bootstrap_sha256']==sha(P/'unit6-qualified-output-prefilter-bootstrap.py')", "auth['independent_pipeline_sha256']==ORIGINAL_COORDINATOR_SHA and auth['bootstrap_sha256']==sha(U/'unit6-qualified-output-prefilter-bootstrap.py')")
replace("'single_BLAS_thread_only_for_new_Mac_independent_children':True", "'runtime_adapter':'Linux_observed_inherited_resources_v1','runtime_route_sha256':ROUTE_SHA,'resource_settings_changed':False")
replace("env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')", "env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')")
replace("[Q/'qualified_query_cache_entry.py','--database',db,'--database-sha256',dbsha,'--output',out/kind]", "[P/'qualified_query_cache_linux_entry.py','--route',ROUTE,'--route-sha256',ROUTE_SHA,'--database',db,'--database-sha256',dbsha,'--output',out/kind]")
replace("helper=load('unchanged_strict_partial_join',Q/'verify_partial_report_index.py');joined=helper.verify(indexpath,sha(indexpath))", "helper=load('strict_source_aware_Linux_partial_join',P/'read_linux_source_aware_cases.py');joined=helper.verify(indexpath,sha(indexpath),ROUTE,ROUTE_SHA)")
replace('q.validate_qualification()', 'q.validate_complete_qualification(ROUTE,ROUTE_SHA)')
new=source.encode();compile(new,'run_complete_unit6_six_checks_linux.py','exec')
tree=ast.parse(new);oldtree=ast.parse(raw)
def calls(t):
 return {n.args[0].value:ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run' and n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str)}
assert calls(tree)==calls(oldtree) # Raw and factor numeric CLI arguments, unchanged.
oldf={n.name:ast.dump(n,include_attributes=False) for n in oldtree.body if isinstance(n,ast.FunctionDef)}
newf={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
for key in ['sha','load','save','shutil_copy']:assert oldf[key]==newf[key]
def asserts(t):return [ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Assert)]
# Every original main assertion remains unchanged except the explicit coordinator source binding.
om=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name=='main');nm=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
oa=asserts(om);na=asserts(nm);assert len(oa)==len(na) and sum(x!=y for x,y in zip(oa,na))==1
assert 'OPENBLAS_NUM_THREADS=' not in source and 'CUDA_VISIBLE_DEVICES=' not in source
target=L/'run_complete_unit6_six_checks_linux.py';assert not target.exists();target.write_bytes(new)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),original_coordinator_sha256=pin,new_coordinator_sha256=hashlib.sha256(new).hexdigest(),new_bytes=len(new),route_sha256=route_sha,original_raw_and_factor_CLI_AST_unchanged=True,original_main_assertions=len(oa),only_original_main_assertion_changed='Original frozen coordinator SHA remains contract-bound while the new Linux adapter is separately route-bound',utility_function_AST_unchanged=True,complete_historical_source_gate_retained=True,original_semantic_commands_except_fresh_runtime_entry_unchanged=True,added_resource_caps=False,GPU_disabled=False,software_compile_passed=True,numeric_or_model_executed=False,complete_Linux_route_qualified=False,source_base64=base64.b64encode(new).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=45)
with (D/'linux-coordinator-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'run_complete_unit6_six_checks_linux.py').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
with (D/'linux-coordinator-source-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
