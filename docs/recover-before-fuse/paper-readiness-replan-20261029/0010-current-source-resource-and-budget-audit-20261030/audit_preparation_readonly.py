"""Inspect the unused0010 source/once/resource contract; never import its controller or dispatch."""
from pathlib import Path
import ast, hashlib, json
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path(__file__).resolve().parent.parent
D=P/'prefix-jumps-once-candidate/sequence0010-preparation'
OUT=Path(__file__).resolve().parent

def ref(f):
 f=Path(f).resolve()
 with f.open('rb') as s: h=hashlib.file_digest(s,'sha256').hexdigest()
 return dict(path=str(f),bytes=f.stat().st_size,sha256=h)

def pinned(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())

old=json.loads((P/'0010-current-once-authority-and-ready-source-audit-20261030T060955.json').read_bytes())
for pin in old['current_source_refs'].values(): assert ref(pin['path'])==pin
manifest=json.loads((D/'source-stage-manifest.json').read_bytes())
assert manifest['sequence']=='0010' and manifest['file_count']==len(manifest['files'])==20
assert sum(x['bytes'] for x in manifest['files'])==manifest['total_bytes']==186891
files={}
for row in manifest['files']:
 pin=ref(row['source']);assert pin['bytes']==row['bytes'] and pin['sha256']==row['sha256']
 files[row['name']]=pin
c=json.loads((D/'sequence0010-payload-cache-retry-contract.json').read_bytes())
sealed=pinned(files[c['metadata']['sealed']['name']])
assert sealed['decoded_bytes']==c['resources']['expected_decoded_scratch_bytes']==1039708160
assert c['resources']['wall_seconds']==14400 and c['resources']['original_wall_deadline_preserved']
assert c['resources']['free_reserve_bytes']==8589934592
assert c['resources']['scratch_identity_max_bytes']==2147483648
assert c['resources']['CPU_RAM_affinity_BLAS_limits_added'] is False
assert c['resources']['CUDA_global_limit_added'] is False
controller=ast.parse((D/'control_retry0010_once.py').read_text())
remote=next(ast.literal_eval(n.value) for n in controller.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets))
rtree=ast.parse(remote)
needed=next(n.value for n in rtree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='needed' for t in n.targets))
expected={}
for mode in ['resources','stage','preflight','numeric']:
 actual=eval(compile(ast.Expression(needed),'actual_needed_expression','eval'),{'manifest':manifest,'mode':mode})
 target=sealed['decoded_bytes']+c['resources']['free_reserve_bytes']+(manifest['total_bytes'] if mode in ['resources','stage'] else 0)
 assert actual==target
 expected[mode]=actual
runner=ast.parse((D/'run_sequence0010_payload_cache_retry.py').read_text())
assert sum(isinstance(n,ast.Call) and ast.unparse(n.func)=='signal.alarm' and len(n.args)==1 and isinstance(n.args[0],ast.Constant) and n.args[0].value==14400 for n in ast.walk(runner))==1
assert 'driver.verify_sequence(database, sealed[\'decoded_sha256\'], refs, admission, progress)' in ast.unparse(runner)
for tree in [controller,rtree,runner]:
 assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['setrlimit','sched_setaffinity','putenv','unsetenv'] for n in ast.walk(tree))
assert "'--gpus', 'all'" in ast.unparse(rtree)
for flag in ['--cpus','--cpuset-cpus','--cpu-quota','--memory','--memory-swap','--gpus=none']:
 assert not any(isinstance(n,ast.Constant) and isinstance(n.value,str) and (n.value==flag or n.value.startswith(flag+'=')) for n in ast.walk(rtree))
assert 'CUDA_VISIBLE_DEVICES' not in remote
op=json.loads((P/'operating-plan-current.json').read_bytes())
state=op['current_snapshot']['teacher1337']['sequence0010_retry_state']
assert not state['execution_started'] and state['prior_once_consumed']
assert not state['new_specific_reply_not_received']
grant=pinned(state['current_series_specific_authority'])
assert grant['approved'] and grant['direct_human_message_received'] and grant['existing_prepared0010_parser_retry_included_once']
slot=next(s for s in grant['slots'] if s['sequence']=='0010')
assert slot['attempt_slot']==state['current_once_slot']
assert slot['max_next_attempt_count']==slot['source_staging_count']==slot['source_preflight_count']==slot['execution_count']==1
assert slot['existing_individual_grants_alias_same_slot_not_additional_attempts']
assert not slot['automatic_retry_after_new_failure']
assert grant['keep_existing_predecessor_terminal_and_preservation_conditions']
assert grant['per_sequence_original_wall_and_work_budgets_preserved']
for mode in ['stage','preflight','numeric']:
 assert not (D/(mode+'-local-once-request.json')).exists()
references=[]
for item in c['factor_reference_assets']:
 pin=ref(item['path']);assert pin['bytes']==item['bytes'] and pin['sha256']==item['sha256'];references.append(pin)
result=dict(kind='unused0010_source_storage_wall_and_series_authority_readonly_audit_v1',at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
 sequence='0010',seed=1337,source_task=c['task_id'],original_events=124,original_factor_rows=2003,
 entry=ref(D/'run_sequence0010_payload_cache_retry.py'),controller=ref(D/'control_retry0010_once.py'),collector=ref(D/'collect_retry0010_once.py'),contract=ref(D/'sequence0010-payload-cache-retry-contract.json'),manifest=ref(D/'source-stage-manifest.json'),
 all20_staged_source_files_current_full_SHA=files,all4_final_model_reference_files_current_full_SHA=references,
 own_original_sealed_storage=files[c['metadata']['sealed']['name']],own_decoded_bytes=sealed['decoded_bytes'],
 original_required_free_bytes_by_mode=expected,own_resource_estimate_correct_no_source_change_required=True,
 original_wall_seconds_preserved=14400,no_new_CPU_RAM_thread_affinity_caps=True,GPU_not_masked_by_controller=True,
 scratch_file_identity_limit_bytes=2147483648,scratch_file_limit_not_RAM_cap=True,
 semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
 current_series_authority=state['current_series_specific_authority'],same_one_slot=slot,
 current_prepared_sources_unchanged=True,new_attempt_started=False,source_staging_started=False,numeric_or_model_executed=False,
 remote_resource_admission_not_run=True,remote_markers_not_inspected=True,current_0080_preserved=True,
 serial_predecessor_conditions_unchanged=True,full0010_within_original_wall_not_proven=True,
 no_ssh_or_ClearML_calls=True,automatic_retry=False,new_qualified_sequences=0,goal_complete=False)
f=OUT/('source-resource-budget-and-one-slot-audit-'+datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')
with f.open('x') as s:json.dump(result,s,ensure_ascii=False,indent=2);s.write('\n')
print(json.dumps({'audit':ref(f),'own_decoded_bytes':result['own_decoded_bytes'],'original_wall_seconds':14400,'modes':expected,'source_changes':False,'new_attempt':False},ensure_ascii=False))
