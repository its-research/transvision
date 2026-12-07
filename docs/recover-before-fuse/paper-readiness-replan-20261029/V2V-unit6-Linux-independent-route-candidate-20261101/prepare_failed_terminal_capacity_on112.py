"""Extend unexecuted capacity supervisor with failed-only preservation admission."""
from pathlib import Path
import subprocess,json,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import ast,sys,json,base64,hashlib,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');D=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101'
b=base64.b64decode(p['gate'],validate=True);compile(b,'failed_preservation_capacity_gate.py','exec');q=D/'failed_preservation_capacity_gate.py';assert not q.exists();q.write_bytes(b)
sys.path.insert(0,str(D));from failed_preservation_capacity_gate import plan_failed_preservation
GB=1024**3;rows={'failed-log':dict(bytes=0),'failed-partial-unit':dict(bytes=4096)}
good=plan_failed_preservation(rows,available_bytes=GB,MemAvailable_bytes=16*GB);assert good['admitted'] and good['extracted_bytes']==0
negative=[]
for label,free,mem in [('low_tmpfs',1,16*GB),('low_memory',GB,1),('exact_tmpfs_boundary',4096+64*1024**2,16*GB),('exact_RAM_boundary',GB,4096+8*GB)]:
 assert not plan_failed_preservation(rows,available_bytes=free,MemAvailable_bytes=mem)['admitted'];negative.append(label)
for value in [True,-1,1.0]:
 try:plan_failed_preservation({'bad':dict(bytes=value)},available_bytes=GB,MemAvailable_bytes=16*GB)
 except AssertionError:negative.append('invalid_size_type_or_negative')
 else:raise AssertionError('Invalid artifact size accepted')
old=D/'complete_unit6_pipeline_linux_capacity_once.py';raw=old.read_bytes();assert hashlib.sha256(raw).hexdigest()=='bd33dcd306f4dc25ac336f37a493d363b9d6aec0fc4472e90c48a2b76907575e'
source=raw.decode();a=source.index("    if status != 'completed':");b=source.index("    claim = OUT.parent",a)
source=source[:a]+"""    if status == 'completed':
        if not a.capacity_proof or not a.capacity_proof_sha256:
            print(json.dumps(dict(held_exact_collection_capacity_proof_missing=True,numeric_attempt_consumed=False)))
            return
        from collection_capacity_proof_gate import require_current_capacity
        capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256)
    else:
        from failed_preservation_capacity_gate import require_failed_preservation_capacity
        capacity = require_failed_preservation_capacity(task,OUT.parent)
"""+source[b:]
oldcheck="    capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256)\n    save(claim,"
assert source.count(oldcheck)==1
source=source.replace(oldcheck,"    capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256) if status == 'completed' else require_failed_preservation_capacity(task,OUT.parent)\n    save(claim,")
new=source.encode();compile(new,'complete_unit6_pipeline_linux_terminal_once.py','exec');ot=ast.parse(raw);nt=ast.parse(new)
def fn(t,n):return next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
def assertions(t):return [ast.dump(x,include_attributes=False) for x in ast.walk(t) if isinstance(x,ast.Assert)]
assert assertions(fn(ot,'main'))==assertions(fn(nt,'main'))
for n in ['bindings','qualified_numeric_runtime','run','sha','save','now','args_as_text']:assert ast.dump(fn(ot,n),include_attributes=False)==ast.dump(fn(nt,n),include_attributes=False)
# An unsuccessful production reaches original collection but can never reach a numeric run.
body=fn(nt,'main');tries=[n for n in body.body if isinstance(n,ast.Try)];assert len(tries)==1
tb=tries[0].body
collect_pos=next(i for i,n in enumerate(tb) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='run')
guard_pos=next(i for i,n in enumerate(tb) if isinstance(n,ast.Assert) and ast.dump(n.test,include_attributes=False)==ast.dump(ast.parse("status == 'completed'",mode='eval').body,include_attributes=False))
numeric_pos=next(i for i,n in enumerate(tb) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='run')
assert collect_pos<guard_pos<numeric_pos
q=D/'complete_unit6_pipeline_linux_terminal_once.py';assert not q.exists();q.write_bytes(new)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),failed_capacity_gate_sha256=hashlib.sha256((D/'failed_preservation_capacity_gate.py').read_bytes()).hexdigest(),terminal_supervisor_sha256=hashlib.sha256(new).hexdigest(),terminal_supervisor_bytes=len(new),negative_capacity_controls=len(negative),positive_zero_byte_log_and_failed_partial_preservation_passed=True,original_main_assertions_and_child_run_AST_preserved=True,original_successful_status_assertion_after_collection_before_any_numeric_run_verified=True,actual_production_or_collection_started=False,numeric_or_model_executed=False,resource_caps_added=False,complete_Linux_runtime_qualified=False,source_base64=base64.b64encode(new).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(gate=base64.b64encode((D/'failed_preservation_capacity_gate.py').read_bytes()).decode())),capture_output=True,text=True,timeout=45)
with (D/'failed-terminal-capacity-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'complete_unit6_pipeline_linux_terminal_once.py').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
with (D/'failed-terminal-capacity-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
