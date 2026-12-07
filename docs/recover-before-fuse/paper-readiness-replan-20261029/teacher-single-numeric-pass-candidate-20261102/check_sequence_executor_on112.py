"""Compare observer to the qualified control observer; exercise restoration only."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import ast,base64,copy,hashlib,importlib.util,io,json,sys,time,types
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf-single-pass-sequence-executor-controls-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['executor'],validate=True);compile(raw,'single_pass_sequence_executor.py','exec')
path=root/'single_pass_sequence_executor.py';path.write_bytes(raw)
spec=importlib.util.spec_from_file_location('candidate_executor_software_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
reference=base64.b64decode(p['reference'],validate=True)
assert hashlib.sha256(reference).hexdigest()=='b08022fd7481e0a03dbc71c0cae3d5fccdd9fba7a7a54a09aed5e87e77687911'
tree=ast.parse(reference)
observed=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='observed')
canonical=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='canonical')
factory=ast.parse('def factory():\n count=0\n return None\n').body[0]
factory.body=[factory.body[0],copy.deepcopy(observed)]+ast.parse('return observed, lambda: count').body
namespace=dict(hashlib=hashlib,json=json,time=time,a=types.SimpleNamespace(child='software-only'),
 begin=time.perf_counter(),cpu=time.process_time())
exec(compile(ast.fix_missing_locations(ast.Module(body=[canonical,factory],type_ignores=[])),'qualified_reference_observer_unchanged','exec'),namespace)
records=[]
for i in range(12):
 records.append((dict(component=i,probe_witness=dict(before_sha256=hashlib.sha256(('before'+str(i)).encode()).hexdigest(),after_sha256=hashlib.sha256(('after'+str(i)).encode()).hexdigest())),dict(frame=i),dict(budget=256),lambda _:None))
def callback(record,context,config,witness):
 return dict(component=record['component'],max_abs_error=0.0,charged_steps=context['frame'],signed_model_progress=-0.25)
ref_requests,ref_results=io.BytesIO(),io.BytesIO()
namespace.update(original=callback,qr=ref_requests,rr=ref_results,aggregate=hashlib.sha256())
reference_call,reference_count=namespace['factory']()
expected=[reference_call(*args) for args in records]
requests,results=io.BytesIO(),io.BytesIO();progress=[]
recorder=m.RecordingNumeric(callback,requests,results,progress.append)
actual=[recorder(*args) for args in records]
assert actual==expected and recorder.started==recorder.completed==reference_count()==12
assert requests.getvalue()==ref_requests.getvalue() and results.getvalue()==ref_results.getvalue()
assert recorder.aggregate.hexdigest()==namespace['aggregate'].hexdigest()
sentinel={};identity_recorder=m.RecordingNumeric(lambda *a:sentinel,io.BytesIO(),io.BytesIO(),lambda _:None)
assert identity_recorder(*records[0]) is sentinel
class Tree:
 def __init__(self):pass
 def _verify(self):return 'original-tree'
 def ancestor(self):pass
 def cut(self):pass
 def upper(self):pass
numeric=types.SimpleNamespace(RootTree=Tree,tree_module=types.SimpleNamespace(IndependentRootTree=Tree),verify_candidate=callback)
def derived(self):return 'derived-tree'
with m.scoped_bindings(numeric,derived,recorder):
 assert numeric.verify_candidate is recorder
 assert numeric.RootTree()._verify()=='derived-tree'
assert numeric.RootTree is numeric.tree_module.IndependentRootTree is Tree
assert numeric.verify_candidate is callback and recorder.trees==dict(started=1,completed=1)
try:
 with m.scoped_bindings(numeric,derived,recorder):raise RuntimeError('synthetic failure')
except RuntimeError:pass
else:raise AssertionError('exception swallowed')
assert numeric.RootTree is numeric.tree_module.IndependentRootTree is Tree and numeric.verify_candidate is callback
try:
 with m.scoped_bindings(numeric,derived,recorder):numeric.verify_candidate=lambda *a:None
except AssertionError:pass
else:raise AssertionError('binding mutation accepted')
assert numeric.RootTree is numeric.tree_module.IndependentRootTree is Tree and numeric.verify_candidate is callback
def fail(*args):raise ValueError('synthetic numeric failure')
failed_requests,failed_results=io.BytesIO(),io.BytesIO()
failed=m.RecordingNumeric(fail,failed_requests,failed_results,lambda _:None)
try:failed(*records[0])
except ValueError:pass
else:raise AssertionError('numerical exception swallowed')
assert failed.started==1 and failed.completed==0
assert not failed_requests.getvalue() and not failed_results.getvalue()
assert ast.dump(factory.body[1],include_attributes=False)==ast.dump(observed,include_attributes=False)
source=raw.decode()
for forbidden in ('setrlimit','sched_setaffinity','os.environ','CUDA_VISIBLE_DEVICES','Task.enqueue','Task.clone'):
 assert forbidden not in source
result=dict(executor_SHA256=hashlib.sha256(raw).hexdigest(),executor_bytes=len(raw),
 qualified_reference_source_SHA256=hashlib.sha256(reference).hexdigest(),reference_observer_AST_unchanged=True,
 synthetic_requests=12,request_bytes_equal=True,result_bytes_equal=True,result_aggregate_equal=True,
 original_return_object_identity_preserved=True,bindings_restored_after_success=True,
 bindings_restored_after_exception=True,unexpected_binding_mutation_rejected_and_restored=True,
 numeric_failure_not_counted_completed_or_written=True,no_new_resource_caps_or_task_actions=True,
 actual_verify_targets_called=False,actual_model_or_numerical_oracles_executed=False,
 integrated_Linux0087_qualification_still_required=True,full_cohort_qualified=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    p=dict(executor=base64.b64encode((H/'single_pass_sequence_executor.py').read_bytes()).decode(),reference=base64.b64encode((H/'compare_once.py').read_bytes()).decode())
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
    with (H/'sequence-executor-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'sequence-executor-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
