"""Prepare the alias package binding and fail-early child import gate on112."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast
p=json.load(sys.stdin);raw=base64.b64decode(p['bootstrap'],validate=True);assert hashlib.sha256(raw).hexdigest()=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210';old=raw.decode();s=old
helper='''def verify_cuda_module_closure(job,workspace):
 # No database/model inputs; use the exact interpreter and cwd of the later child.
 root=Path(job)/'cuda-fresh';pins=json.loads((Path(job)/'source-pins.json').read_bytes())
 names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
 for name in names:assert sha(root/name)==pins['cuda-fresh/'+name]
 assert pins['cuda-fresh/frozen_cpu_reference.py']==pins['cuda-fresh/oracle.py']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 assert (root/'frozen_cpu_reference.py').read_bytes()==(root/'oracle.py').read_bytes()
 code="""
from pathlib import Path
import sys,json,hashlib
import independent_batched_history as backend
import frozen_cpu_reference as original
import full_sequence_GPU_candidate as candidate
import bulk_kernel_candidate as bulk
root=Path.cwd();assert Path(original.__file__).resolve()==root/'frozen_cpu_reference.py'
assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
assert original.ATOL==original.RTOL==candidate.ATOL==candidate.RTOL==1e-8
bulk.make_kernel(candidate.Kernel)
print(json.dumps(dict(only_module_import_and_source_checks=True,original_CPU_reference_loaded=True,NumPy=sys.modules['numpy'].__version__,GPU_or_model_or_database_math_executed=False,full_numeric_acceptance=False)))
"""
 run=subprocess.run([sys.executable,'-B','-c',code],cwd=root,env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True)
 result=dict(exit=run.returncode,stdout=run.stdout,stderr=run.stderr,source_files={n:pins['cuda-fresh/'+n] for n in names},numerical_or_model_inputs_supplied=False)
 durable(Path(workspace)/'cuda-module-preflight.json',result)
 assert run.returncode==0,run.stderr
 observed=json.loads(run.stdout);assert observed['original_CPU_reference_loaded'] is True and observed['GPU_or_model_or_database_math_executed'] is False
 return result

'''
s=s.replace("'paired-runtime-job':{'bytes':1791255,'sha256':'a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'}", "'paired-runtime-job':{'bytes':1791462,'sha256':'da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'}")
assert s!=old
assert s.count('def main():\n')==1;s=s.replace('def main():\n',helper+'def main():\n')
line="  for name,spec in ASSETS.items():\n   owner=job_publisher if name=='paired-runtime-job' else publisher"
assert s.count(line)==1;s=s.replace(line,"  for name,spec in ASSETS.items():\n   if name!='paired-runtime-job':continue\n   owner=job_publisher if name=='paired-runtime-job' else publisher")
anchor="  validate_source_bundle(job,pins)\n  manifest=json.loads"
replacement="  validate_source_bundle(job,pins)\n  report['module_import_preflight']=verify_cuda_module_closure(job,workspace);print(json.dumps(dict(stage='cuda_fresh_dependency_import_passed',source_files=6,numeric_acceptance=False)),flush=True)\n  fetch(publisher.artifacts['full-original-namespace'],workspace/'full-original-namespace.tar',ASSETS['full-original-namespace']);print(json.dumps(dict(stage='asset_SHA_passed',name='full-original-namespace',bytes=ASSETS['full-original-namespace']['bytes'])),flush=True)\n  manifest=json.loads"
assert s.count(anchor)==1;s=s.replace(anchor,replacement)
upload="uploads=[('original-gates-materialization'";assert s.count(upload)==1;s=s.replace(upload,"uploads=[('cuda-module-preflight',workspace/'cuda-module-preflight.json'),('original-gates-materialization'")
compile(s,'bootstrap_reference_alias_dependency_first.py','exec')
original_functions={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)};new_functions={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)};changed=[n for n in original_functions if original_functions[n]!=new_functions[n]];assert changed==['main']
# Reversal proves source changes are limited to package binding, preflight and fetch order.
reversed=s.replace(helper,'',1).replace("   if name!='paired-runtime-job':continue\n",'',1).replace(replacement,anchor,1).replace("uploads=[('cuda-module-preflight',workspace/'cuda-module-preflight.json'),('original-gates-materialization'",upload,1).replace("'paired-runtime-job':{'bytes':1791462,'sha256':'da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'}","'paired-runtime-job':{'bytes':1791255,'sha256':'a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'}")
assert ast.dump(ast.parse(reversed),include_attributes=False)==ast.dump(ast.parse(old),include_attributes=False)
root=Path('/home/lbin/rbf-mainforest-reference-alias-bootstrap-preparation-20261102');root.mkdir(exist_ok=False);q=root/'bootstrap_reference_alias_dependency_first.py';q.write_text(s)
report=dict(source_bytes=len(s.encode()),source_SHA256=hashlib.sha256(s.encode()).hexdigest(),original_bootstrap_SHA256=hashlib.sha256(raw).hexdigest(),original_resource_storage_and_frozen_gate_functions_unchanged=True,original_main_AST_reverse_passed=True,imports_checked_before_original_namespace_fetch_and_rank_database_reads=True,model_input_or_numeric_functions_or_budgets_or_tolerances_changed=False,Task_created=False)
(root/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source=base64.b64encode(s.encode()).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(bootstrap=base64.b64encode((C/'split-bootstrap-original-namespace-repair-20261102.py').read_bytes()).decode())),text=True,capture_output=True,timeout=30);(H/'bootstrap-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;v=json.loads(r.stdout);(H/'bootstrap_reference_alias_dependency_first.py').write_bytes(base64.b64decode(v['source'],validate=True));(H/'bootstrap-preparation-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
