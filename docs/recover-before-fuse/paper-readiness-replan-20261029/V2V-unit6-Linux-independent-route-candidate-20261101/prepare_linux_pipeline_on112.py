"""Prepare an explicit Linux supervisor retaining the original unit6 sequence."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import ast,hashlib,json,base64,datetime
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');base=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029';U=base/'V2V-unit6-held-original-complete-preparation-20261030';L=base/'V2V-unit6-Linux-independent-route-candidate-20261101'
old=U/'complete_unit6_pipeline_once.py';raw=old.read_bytes();source=raw.decode();original_sha=hashlib.sha256(raw).hexdigest()
route_sha=hashlib.sha256((L/'route-source-pins.json').read_bytes()).hexdigest()
newpins={'run_complete_unit6_six_checks_linux.py':'778633e78091148792492c1237fc7417032a700839171092c2071da85061cbc1','collect_unit6_six_checks_linux.py':'005642c096fa5e97aba5c8dd9175531c90ce9de5b7498ac55038b28a2baaf1d4'}
for name,pin in newpins.items():assert hashlib.sha256((L/name).read_bytes()).hexdigest()==pin
def replace(a,b):
 global source
 assert source.count(a)==1,(a,source.count(a));source=source.replace(a,b)
replace('from unit6_release_gate import authority', "import sys\nfrom pathlib import Path\nU=Path(__file__).resolve().parent.parent/'V2V-unit6-held-original-complete-preparation-20261030'\nsys.path.insert(0,str(U))\nfrom unit6_release_gate import authority")
replace("NUMERIC_PY = BASE / 'V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'", "NUMERIC_PY = Path(sys.executable)\nROUTE=P/'route-source-pins.json'\nROUTE_SHA="+repr(route_sha)+"\nLINUX_PINS="+repr(newpins))
replace("sys.platform == 'darwin'", "sys.platform == 'linux'")
replace('assert sha(P / name) == digest, name', 'assert sha(U / name) == digest, name')
replace("contract = json.loads((P / 'unit6-source-bound-execution-contract.json').read_bytes())", "contract = json.loads((U / 'unit6-source-bound-execution-contract.json').read_bytes())\n    for name, pin in LINUX_PINS.items():\n        assert sha(P/name)==pin\n    assert sha(ROUTE)==ROUTE_SHA")
replace("submission = json.loads((P / 'unit6-submission.json').read_bytes())", "submission = json.loads((U / 'unit6-submission.json').read_bytes())")
begin=source.index('def qualified_numeric_runtime():');end=source.index('\ndef run(',begin)
source=source[:begin]+"""def qualified_numeric_runtime():
    from runtime_readonly import inspect_numpy_blas
    import qualified_query_cache_linux_entry as adapter
    import numpy
    adapter.validate_complete_qualification(ROUTE,ROUTE_SHA)
    return dict(python=sys.executable,NumPy=numpy.__version__,BLAS=inspect_numpy_blas(numpy),resource_settings_changed=False,numeric_execution=False)

"""+source[end:]
replace("TASK_ID = json.loads((P / 'unit6-submission.json').read_bytes())['task_id']", "TASK_ID = json.loads((U / 'unit6-submission.json').read_bytes())['task_id']")
replace("claim = P / 'complete-unit6-authorized-pipeline-runtime-route.once.json'", "claim = OUT.parent / 'complete-unit6-authorized-Linux-pipeline.once.json'")
replace("[P / 'collect_complete_unit6_candidate.py', '--output', collected]", "[U / 'collect_complete_unit6_candidate.py', '--output', collected]")
replace("[P / 'run_complete_unit6_six_checks.py', '--collected', collected, '--execution-contract', P / 'unit6-source-bound-execution-contract.json']", "[P / 'run_complete_unit6_six_checks_linux.py', '--collected', collected, '--execution-contract', U / 'unit6-source-bound-execution-contract.json']")
replace("[P / 'collect_unit6_six_checks.py', '--collected', collected, '--observed-supervisor-exit-code', str(code)]", "[P / 'collect_unit6_six_checks_linux.py', '--collected', collected, '--observed-supervisor-exit-code', str(code)]")
new=source.encode();compile(new,'complete_unit6_pipeline_linux_once.py','exec')
ot=ast.parse(raw);nt=ast.parse(new)
def main(t):return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='main')
def asserts(t):return [ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Assert)]
assert asserts(main(ot))==asserts(main(nt))
for name in ['sha','now','save','args_as_text','run']:
 a=next(n for n in ot.body if isinstance(n,ast.FunctionDef) and n.name==name);b=next(n for n in nt.body if isinstance(n,ast.FunctionDef) and n.name==name)
 assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
assert "OPENBLAS_NUM_THREADS" not in source and 'CUDA_VISIBLE_DEVICES' not in source
target=L/'complete_unit6_pipeline_linux_once.py';assert not target.exists();target.write_bytes(new)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),original_pipeline_sha256=original_sha,Linux_pipeline_sha256=hashlib.sha256(new).hexdigest(),Linux_pipeline_bytes=len(new),original_main_assertions_AST_identical=True,original_main_assertion_count=len(asserts(main(ot))),original_child_supervisor_wait_exit_capture_and_no_retry_run_AST_identical=True,original_collection_source_preserved=True,original_producer_authority_and_contract_retained=True,original_source_sha_checks_retained_at_original_U_namespace=True,complete_historical_source_qualification_still_required=True,all_new_numeric_and_terminal_sources_exact_SHA_bound=True,added_resource_caps_or_GPU_disabling=False,actual_pipeline_execution_started=False,complete_Linux_route_qualified=False,source_base64=base64.b64encode(new).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=45)
with (D/'linux-pipeline-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'complete_unit6_pipeline_linux_once.py').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
with (D/'linux-pipeline-source-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
