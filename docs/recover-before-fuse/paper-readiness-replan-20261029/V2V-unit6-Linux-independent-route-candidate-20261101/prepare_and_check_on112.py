"""Stage code and run synthetic/runtime controls on112, never on Mac."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent;Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027'
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');B=Path('/Volumes/Data/test/recover-before-fuse');base=Path('local-workspace/transvision/docs/recover-before-fuse');ns=root/'namespace';D=ns/base/'paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101';Q=ns/base/'V2V-fresh-state-query-cache-candidate-20261027'
assert not D.exists();D.mkdir();Q.mkdir(exist_ok=True)
adapter_sources={}
for name,b64 in p['new_sources'].items():
 b=base64.b64decode(b64,validate=True);compile(b,name,'exec');(D/name).write_bytes(b);adapter_sources[name]=hashlib.sha256(b).hexdigest()
oldpins={'qualified_query_cache_entry.py':'278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912','oracle_query_cache_candidate.py':'323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865','blas_readonly.py':'bceb89b6bf99ac9d5b24c528f2e76c6cdc8b9a723ac436c6737d24c055b6974d','join_full81_qualified_query_cache_candidate.py':'c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'}
for name,b64 in p['old_sources'].items():
 b=base64.b64decode(b64,validate=True);assert hashlib.sha256(b).hexdigest()==oldpins[name]
 if (Q/name).exists():assert (Q/name).read_bytes()==b
 else:(Q/name).write_bytes(b)
route=dict(kind='V2V_original_qualified_cache_Linux_runtime_adapter_candidate_v1',adapter_sources=adapter_sources,original_sources=oldpins,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],original_complete_historical_control_required=True,original_per_case_join_loop_unchanged=True,source_data_download_or_numeric_execution_authorized_by_this_file=False,full_route_qualified=False)
route_raw=(json.dumps(route,indent=2)+'\n').encode();(D/'route-source-pins.json').write_bytes(route_raw);route_sha=hashlib.sha256(route_raw).hexdigest()
code=r"""
from pathlib import Path
import sys,json,hashlib,ast,copy,numpy,os
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101');sys.path.insert(0,str(D))
import qualified_query_cache_linux_entry as entry
import read_linux_source_aware_cases as reader
from runtime_readonly import inspect_numpy_blas
route_file=D/'route-source-pins.json';rh=entry.sha(route_file);route=json.loads(route_file.read_bytes())
old=entry.sources(route_file,rh);pools=inspect_numpy_blas(numpy)
# The math functions and selected-state export stay the frozen original AST.
manifest=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/persistent-oracle-bindings-20261024/manifest.json');m=json.loads(manifest.read_bytes());orig=Path(m['sources']['fresh_state']['path']);candidate=entry.Q/'oracle_query_cache_candidate.py'
def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}
assert functions(orig)==functions(candidate)
def outputs(path):
 cls=next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='Kernel')
 return ast.dump(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='outputs'),include_attributes=False)
assert outputs(orig)==outputs(candidate)
source,preamble,loop=reader.original_loop();original=next(n for n in ast.parse(source.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='join');ol=next(n for n in original.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='case');assert ast.dump(loop,include_attributes=False)==ast.dump(ol,include_attributes=False)
binding=dict(kind='fresh_state',entry_sha256=route['adapter_sources']['qualified_query_cache_linux_entry.py'],runtime_route_sha256=rh,runtime_adapter='Linux_observed_inherited_resources_v1',original_source_sha256=entry.ORIGINAL_SHA,qualified_candidate_sha256=entry.CANDIDATE_SHA,qualification_readback_sha256=entry.QUALIFICATION_SHA,reference_qualified_entry_sha256=entry.REFERENCE_SHA,NumPy='1.26.4',BLAS=pools,original_checker_replaced=False,automatic_retry=False,resource_settings_changed=False)
reader.require_linux_binding('fresh_state',binding,route,rh);controls=[]
for name,value in [('entry_sha256','bad'),('runtime_route_sha256','bad'),('runtime_adapter','bad'),('original_source_sha256','bad'),('qualified_candidate_sha256','bad'),('qualification_readback_sha256','bad'),('reference_qualified_entry_sha256','bad'),('NumPy','2.0'),('original_checker_replaced',True),('automatic_retry',True),('resource_settings_changed',True)]:
 b=copy.deepcopy(binding);b[name]=value
 try:reader.require_linux_binding('fresh_state',b,route,rh)
 except AssertionError:controls.append(name)
 else:raise AssertionError('Changed binding accepted: '+name)
for name,value in [('sha256','bad'),('RTLD_NOLOAD',False)]:
 b=copy.deepcopy(binding);b['BLAS'][0][name]=value
 try:reader.require_linux_binding('fresh_state',b,route,rh)
 except AssertionError:controls.append('BLAS/'+name)
 else:raise AssertionError('Changed BLAS accepted')
for value in [0,True,1.0]:
 b=copy.deepcopy(binding);b['BLAS'][0]['interfaces'][0]['threads']=value
 try:reader.require_linux_binding('fresh_state',b,route,rh)
 except AssertionError:controls.append('BLAS/thread-type-or-zero')
 else:raise AssertionError('Invalid observation accepted')
try:entry.validate_complete_qualification(route_file,rh)
except FileNotFoundError as e:
 assert str(old.PROOF) in str(e);missing_historical_gate_held=True
else:raise AssertionError('Missing historical control not held')
print(json.dumps(dict(NumPy=numpy.__version__,BLAS=pools,positive_binding_passed=True,negative_binding_rejections=len(controls),negative_binding_cases=controls,all_original_numeric_functions_and_chosen_outputs_AST_equal=True,original_complete_join_per_case_loop_AST_equal=True,original_per_case_assertion_count=sum(isinstance(n,ast.Assert) for n in ast.walk(loop)),missing_historical_control_still_blocks_any_database_open=missing_historical_gate_held,old_qualification_function_not_replaced=True,resource_settings_changed=False,numeric_or_model_executed=False,complete_route_qualified=False)))
"""
compile(code,'Linux-adapter-controls.py','exec');cmd=['docker','run','--name','rbf-unit6-Linux-adapter-controls-20261101','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B)+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,capture_output=True);(root/'Linux-adapter-controls.stdout.log').write_bytes(r.stdout);(root/'Linux-adapter-controls.stderr.log').write_bytes(r.stderr)
print(json.dumps(dict(exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),route_sha256=route_sha,route_base64=base64.b64encode(route_raw).decode(),remote_adapter_root=str(D),numeric_or_model_executed=False)))
'''
payload=dict(new_sources={n:base64.b64encode((D/n).read_bytes()).decode() for n in ['runtime_readonly.py','qualified_query_cache_linux_entry.py','read_linux_source_aware_cases.py']},old_sources={n:base64.b64encode((Q/n).read_bytes()).decode() for n in ['qualified_query_cache_entry.py','oracle_query_cache_candidate.py','blas_readonly.py','join_full81_qualified_query_cache_candidate.py']})
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=120)
with (D/'remote-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f,indent=2)
assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
with (D/'route-source-pins.json').open('xb') as f:f.write(base64.b64decode(d.pop('route_base64'),validate=True))
with (D/'runtime-and-source-controls-on112.json').open('x') as f:json.dump(d,f,indent=2)
print(json.dumps(d))
