"""Prepare Linux terminal source-aware collector; no real report acceptance."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import ast,hashlib,json,base64,datetime
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');P=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029';U=P/'V2V-unit6-held-original-complete-preparation-20261030';L=P/'V2V-unit6-Linux-independent-route-candidate-20261101'
old=U/'collect_unit6_six_checks.py';raw=old.read_bytes();oldsha=hashlib.sha256(raw).hexdigest()
# The original source's fixed coordinator pin remains independently verified.
assert b"COORDINATOR_SHA='d4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211'" in raw
new_driver=L/'run_complete_unit6_six_checks_linux.py';new_sha=hashlib.sha256(new_driver.read_bytes()).hexdigest();assert new_sha=='778633e78091148792492c1237fc7417032a700839171092c2071da85061cbc1'
source=raw.decode()
def replace(a,b):
 global source
 assert source.count(a)==1,(a,source.count(a));source=source.replace(a,b)
replace("COORDINATOR_SHA='d4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211'",'COORDINATOR_SHA='+repr(new_sha))
replace("driver=P/'run_complete_unit6_six_checks.py'", "driver=P/'run_complete_unit6_six_checks_linux.py'")
replace("helper=load('actual_strict_partial_case_join',m.Q/'verify_partial_report_index.py');joined=helper.verify(out/'strict-case-index.json',sha(out/'strict-case-index.json'))", "helper=load('actual_strict_Linux_partial_case_join',m.P/'read_linux_source_aware_cases.py');joined=helper.verify(out/'strict-case-index.json',sha(out/'strict-case-index.json'),m.ROUTE,m.ROUTE_SHA)")
replace("driver,m.Q/'qualified_query_cache_entry.py',m.Q/'full-unit0-control-terminal-readback.json'", "driver,m.P/'qualified_query_cache_linux_entry.py',m.Q/'full-unit0-control-terminal-readback.json',m.ROUTE,m.P/'read_linux_source_aware_cases.py',m.P/'runtime_readonly.py'")
replace("'source_chain_not_rewritten':True", "'source_chain_not_rewritten':True,'explicit_Linux_runtime_route_sha256':m.ROUTE_SHA,'runtime_adapter':'Linux_observed_inherited_resources_v1','original_terminal_reader_sha256':"+repr(oldsha))
new=source.encode();compile(new,'collect_unit6_six_checks_linux.py','exec');ot=ast.parse(raw);nt=ast.parse(new)
def assertions(t):return [ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Assert)]
assert assertions(ot)==assertions(nt)
of={n.name:ast.dump(n,include_attributes=False) for n in ot.body if isinstance(n,ast.FunctionDef)};nf={n.name:ast.dump(n,include_attributes=False) for n in nt.body if isinstance(n,ast.FunctionDef)}
for n in ['sha','load']:assert of[n]==nf[n]
assert "a.observed_supervisor_exit_code==0" in source and "terminal['failure'] is None" in source
target=L/'collect_unit6_six_checks_linux.py';assert not target.exists();target.write_bytes(new)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),original_terminal_reader_sha256=oldsha,Linux_coordinator_sha256=new_sha,collector_sha256=hashlib.sha256(new).hexdigest(),collector_bytes=len(new),original_assertions_AST_identical=True,assertion_count=len(assertions(ot)),original_SHA_and_import_utilities_AST_identical=True,observed_supervisor_exit_zero_and_terminal_failure_none_required=True,full_report_index_reread_required=True,actual_terminal_reader_executed=False,numeric_or_model_executed=False,complete_Linux_route_qualified=False,source_base64=base64.b64encode(new).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=45)
with (D/'linux-terminal-reader-preparation-execution-v2.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'collect_unit6_six_checks_linux.py').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
with (D/'linux-terminal-reader-source-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
