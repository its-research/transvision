"""Only transport source/results onMac. All generation/AST/SHA controls on112."""
from pathlib import Path
import subprocess,shlex,json,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');L=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101';D=L/'disk-collection-route-candidate-20261102'
b=base64.b64decode(p['failed_gate'],validate=True);compile(b,'disk_failed_preservation_capacity_gate.py','exec')
f=D/'disk_failed_preservation_capacity_gate.py'
if f.exists():assert f.read_bytes()==b
else:f.write_bytes(b)
old=L/'complete_unit6_pipeline_linux_terminal_once.py';raw=old.read_bytes();assert hashlib.sha256(raw).hexdigest()=='6e17a651fc3bd476a8c0e821a74b4a2b9a793035ea49632c315b6cf239c87264'
s=raw.decode()
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
replace("U=Path(__file__).resolve().parent.parent/'V2V-unit6-held-original-complete-preparation-20261030'","sys.path.insert(0,str(Path(__file__).resolve().parent))\nU=Path(__file__).resolve().parent.parent.parent/'V2V-unit6-held-original-complete-preparation-20261030'")
replace('P = Path(__file__).resolve().parent','P = Path(__file__).resolve().parent.parent')
replace('from collection_capacity_proof_gate import require_current_capacity','from disk_collection_capacity_gate import require_current_disk_capacity as require_current_capacity')
replace('from failed_preservation_capacity_gate import require_failed_preservation_capacity','from disk_failed_preservation_capacity_gate import require_failed_disk_preservation_capacity as require_failed_preservation_capacity')
new=s.encode();compile(new,'complete_unit6_pipeline_linux_disk_once.py','exec')
ot=ast.parse(raw);nt=ast.parse(new)
def functions(t):return {n.name:ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,ast.FunctionDef)}
of=functions(ot);nf=functions(nt)
unchanged=['sha','now','save','bindings','qualified_numeric_runtime','run','args_as_text']
for name in unchanged:assert of[name]==nf[name],name
assert [ast.dump(n,include_attributes=False) for n in ast.walk(ot) if isinstance(n,ast.Assert)]==[ast.dump(n,include_attributes=False) for n in ast.walk(nt) if isinstance(n,ast.Assert)]
target=D/'complete_unit6_pipeline_linux_disk_once.py';assert not target.exists();target.write_bytes(new)
sys.path.insert(0,str(D));sys.path.insert(1,str(L));import disk_collection_capacity_gate as gate;gate.source_bindings()
import disk_failed_preservation_capacity_gate as fg
assert fg.admission.COLLECTOR_SHA=='ebe49ee4fa53ab38e300fe1c619accb3767666e04694b3025e2fa4d377ca5b59'
pins={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['disk_collection_capacity_gate.py','disk_failed_preservation_capacity_gate.py','complete_unit6_pipeline_linux_disk_once.py']}
contract=dict(kind='V2V_unit6_explicit_native_disk_storage_adapter_candidate_v1',source_pins=pins,original_terminal_supervisor_SHA256=hashlib.sha256(raw).hexdigest(),original_three_capacity_sources=gate.PINS,unchanged_original_numerical_functions_and_tolerances=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],actual_registered_task_archive_and_seal_preinspection_required=True,actual_task_context_native_rw_disk_mount_required=True,original_disk_capacity_formula_unchanged=True,failed_task_outputs_preservation_required=True,no_source_deletion=True,automatic_retry=False,published=False,actual_worker_source_runtime_preflight_passed=False,actual_worker_disk_capacity_admitted=False,complete_route_qualified=False,production_or_independent_execution_authorized_by_this_file=False)
c=(json.dumps(contract,indent=2)+'\n').encode();(D/'disk-route-source-pins.json').write_bytes(c)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),source_pins=pins,source_sizes={n:(D/n).stat().st_size for n in pins},original_terminal_supervisor_SHA256=hashlib.sha256(raw).hexdigest(),unchanged_functions_AST=unchanged,all_original_assertions_AST_identical=True,exact_registered_archive_and_fresh_disk_guards_required=True,old_frozen_numeric_collectors_not_modified=True,numeric_or_model_executed=False,real_Task_contacted=False,complete_route_qualified=False,contract_SHA256=hashlib.sha256(c).hexdigest(),generated_pipeline=base64.b64encode(new).decode(),contract=base64.b64encode(c).decode())
with (D/'supervisor-source-controls-on112.json').open('x') as f:json.dump({k:v for k,v in result.items() if k not in ['generated_pipeline','contract']},f,indent=2)
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],input=json.dumps({'failed_gate':base64.b64encode((D/'disk_failed_preservation_capacity_gate.py').read_bytes()).decode()}),capture_output=True,text=True,timeout=90)
with (D/'supervisor-preparation-execution.json').open('x') as f:json.dump({'exit':r.returncode,'stderr':r.stderr,'Mac_computation':False},f)
assert r.returncode==0,r.stderr
j=json.loads(r.stdout)
for key,name in [('generated_pipeline','complete_unit6_pipeline_linux_disk_once.py'),('contract','disk-route-source-pins.json')]:
 with (D/name).open('xb') as f:f.write(base64.b64decode(j.pop(key),validate=True))
with (D/'supervisor-source-controls-on112.json').open('x') as f:json.dump(j,f,indent=2)
print(json.dumps(j))
