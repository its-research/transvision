from pathlib import Path
import sys,json,ast,hashlib,subprocess,shutil,base64
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-reference-alias-bootstrap-preparation-20261102');source=root/'bootstrap_reference_alias_dependency_first.py';assert hashlib.sha256(source.read_bytes()).hexdigest()=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
job=Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102/job');output=root/'helper-control-output';output.mkdir();image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
code=r'''
from pathlib import Path
import ast,json,hashlib,os,subprocess,sys
b=Path('/prep/bootstrap_reference_alias_dependency_first.py').read_bytes();assert hashlib.sha256(b).hexdigest()=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
tree=ast.parse(b);fns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['sha','durable','verify_cuda_module_closure']];ns=dict(Path=Path,json=json,hashlib=hashlib,os=os,subprocess=subprocess,sys=sys);exec(compile(ast.Module(body=fns,type_ignores=[]),'actual-bootstrap-helper','exec'),ns)
result=ns['verify_cuda_module_closure'](Path('/job'),Path('/control'));assert result['exit']==0
assert json.loads(result['stdout'])['original_CPU_reference_loaded'] is True
print(json.dumps(dict(actual_same_interpreter_child_import_helper_passed=True,source_files_verified=len(result['source_files']),dependency_gate_before_data=True,actual_model_database_or_GPU_math_executed=False)))
'''
r=subprocess.run(['docker','run','--name','rbf-mainforest-dependency-first-bootstrap-helper-control-20261102','--gpus','all','--read-only','--mount','type=bind,src='+str(root)+',dst=/prep,readonly','--mount','type=bind,src='+str(job)+',dst=/job,readonly','--mount','type=bind,src='+str(output)+',dst=/control','--entrypoint','python',image,'-B','-c',code],capture_output=True,text=True)
report=dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,source_SHA256=hashlib.sha256(source.read_bytes()).hexdigest(),Task_created=False);(root/'real-helper-control.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));assert r.returncode==0,r.stderr
