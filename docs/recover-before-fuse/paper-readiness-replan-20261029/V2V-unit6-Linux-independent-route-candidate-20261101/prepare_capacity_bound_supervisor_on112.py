"""Prepare a capacity-proof-bound successful-production Linux supervisor."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,copy,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');D=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101'
b=base64.b64decode(p['gate'],validate=True);compile(b,'collection_capacity_proof_gate.py','exec');target=D/'collection_capacity_proof_gate.py';assert not target.exists();target.write_bytes(b)
sys.path.insert(0,str(D));import collection_capacity_proof_gate as gate
artifacts={'complete-unit-archive':dict(bytes=100,sha256='a'*64,url='http://10.100.34.118:8081/synthetic')}
plan=dict(compressed_bytes=100,compressed_sha256='a'*64,all_materialized_member_bytes=200,file_count=9,replay_file_count=7,all_archive_member_sizes_observed=True,gzip_CRC_and_ISIZE_checked=True,payload_retained_or_extracted=False,per_member_numeric_or_SHA_acceptance_claimed=False)
proof=dict(task_id='SYNTHETIC-NOT-A-REAL-TASK',registered_artifacts=artifacts,original_frozen_seal_validation_passed=True,original_collector_source_SHA256=gate.admission.COLLECTOR_SHA,original_collector_not_executed=True,numeric_or_model_executed=False,source_payload_stored_or_deleted=False,automatic_retry=False,original_collection_per_member_SHA_still_required=True,exact_full_archive_source_preinspection=plan)
assert gate.verify_proof_record(proof,task_id=proof['task_id'],artifacts=artifacts)==plan
rejections=[]
for section,key,value in [('root','task_id','OTHER'),('root','original_frozen_seal_validation_passed',False),('root','original_collector_source_SHA256','bad'),('root','numeric_or_model_executed',True),('root','automatic_retry',True),('root','source_payload_stored_or_deleted',True),('plan','compressed_bytes',101),('plan','compressed_sha256','bad'),('plan','replay_file_count',6),('plan','all_archive_member_sizes_observed',False),('plan','gzip_CRC_and_ISIZE_checked',False),('plan','all_materialized_member_bytes',True),('plan','payload_retained_or_extracted',True)]:
 bad=copy.deepcopy(proof);(bad if section=='root' else bad['exact_full_archive_source_preinspection'])[key]=value
 try:gate.verify_proof_record(bad,task_id=proof['task_id'],artifacts=artifacts)
 except AssertionError:rejections.append(section+'/'+key)
 else:raise AssertionError('Invalid capacity proof accepted')
old=D/'complete_unit6_pipeline_linux_once.py';raw=old.read_bytes();assert hashlib.sha256(raw).hexdigest()=='72ffbe7abab3db3de8a0602a06ec3529c084476be31d86feffd01e497ef18241'
source=raw.decode()
def replace(a,b):
 global source
 assert source.count(a)==1,(a,source.count(a));source=source.replace(a,b)
replace("ap.add_argument('--output', type=Path)","ap.add_argument('--output', type=Path)\n    ap.add_argument('--capacity-proof',type=Path)\n    ap.add_argument('--capacity-proof-sha256')")
needle="    claim = OUT.parent / 'complete-unit6-authorized-Linux-pipeline.once.json'"
insert="""    if status != 'completed':
        print(json.dumps(dict(task_id=TASK_ID,status=status,unsuccessful_registered_outputs_preserved_on_ClearML=True,local_failed_artifact_readback_still_required=True,numeric_attempt_consumed=False,automatic_retry=False)))
        return
    if not a.capacity_proof or not a.capacity_proof_sha256:
        print(json.dumps(dict(held_exact_collection_capacity_proof_missing=True,numeric_attempt_consumed=False)))
        return
    from collection_capacity_proof_gate import require_current_capacity
    capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256)
"""
replace(needle,insert+needle)
replace("    runtime = qualified_numeric_runtime()\n    save(claim,", "    runtime = qualified_numeric_runtime()\n    # Recheck capacity immediately before the unchanged collector is released.\n    capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256)\n    save(claim,")
replace("    save(OUT / 'numeric-runtime-admission.json', runtime)","    save(OUT / 'numeric-runtime-admission.json', runtime)\n    save(OUT / 'exact-collection-capacity-admission.json',capacity)")
new=source.encode();compile(new,'complete_unit6_pipeline_linux_capacity_once.py','exec');ot=ast.parse(raw);nt=ast.parse(new)
def fn(t,n):return next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
def assertions(t):return [ast.dump(x,include_attributes=False) for x in ast.walk(t) if isinstance(x,ast.Assert)]
assert assertions(fn(ot,'main'))==assertions(fn(nt,'main'))
for n in ['bindings','qualified_numeric_runtime','run','sha','save','now','args_as_text']:assert ast.dump(fn(ot,n),include_attributes=False)==ast.dump(fn(nt,n),include_attributes=False)
q=D/'complete_unit6_pipeline_linux_capacity_once.py';assert not q.exists();q.write_bytes(new)
pins={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['collection_capacity_proof_gate.py','complete_unit6_pipeline_linux_capacity_once.py','admit_registered_collection_storage_once.py','collection_storage_admission.py','historical_archive_stream.py']}
manifest=dict(kind='Linux_unit6_successful_production_supervisor_and_exact_storage_binding_v1',sources=pins,original_collector_unchanged_sha256=gate.admission.COLLECTOR_SHA,actual_historical_source_and_current_capacity_before_collection_required=True,unsuccessful_task_registered_data_preserved=True,unsuccessful_local_readback_route_still_required=True,complete_runtime_route_qualified=False)
mr=(json.dumps(manifest,indent=2)+'\n').encode();(D/'capacity-supervisor-source-pins.json').write_bytes(mr)
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),positive_synthetic_proof_passed=True,negative_proof_rejections=len(rejections),rejections=rejections,original_supervisor_main_assertions_AST_identical=True,original_supervisor_bindings_runtime_and_child_execution_AST_identical=True,source_pins=pins,capacity_supervisor_manifest_sha256=hashlib.sha256(mr).hexdigest(),actual_task_or_artifact_contacted=False,actual_collection_started=False,numeric_or_model_executed=False,complete_runtime_route_qualified=False,supervisor_source_base64=base64.b64encode(new).decode(),manifest_source_base64=base64.b64encode(mr).decode())))
'''
p=dict(gate=base64.b64encode((D/'collection_capacity_proof_gate.py').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(p),capture_output=True,text=True,timeout=45)
with (D/'capacity-supervisor-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
for name,key in [('complete_unit6_pipeline_linux_capacity_once.py','supervisor_source_base64'),('capacity-supervisor-source-pins.json','manifest_source_base64')]:
 with (D/name).open('xb') as f:f.write(base64.b64decode(result.pop(key),validate=True))
with (D/'capacity-supervisor-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
