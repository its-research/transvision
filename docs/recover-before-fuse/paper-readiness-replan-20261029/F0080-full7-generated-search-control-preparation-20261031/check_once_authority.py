"""Authorization-only controls, never imports numerical or real source data."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('once_control_authority_only',P/'run_control_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a=dict(approved=True,direct_human_reply_received=True,scope='F0080_full7_generated_baseline_and_search_promotion_control_once',execution_contract_SHA='1'*64,entry_SHA='2'*64,attempts=1,sequence='0080',seed=1337,event_ordinal=10,components=7,masked_component=41,search_budget=256,action_budget=4096,semantic_ATOL_RTOL=[1e-8,1e-8],baseline_generated_parity_required_before_control=True,common_legal_action_domain_retained=True,late_action_recovery_allowed=True,raw_support_residual_and_source_costs_retained=True,no_GT_model_9D_or_full_sequence_execution=True,no_new_CPU_RAM_thread_affinity_GPU_limits=True,existing_processes_and_failed_results_preserved=True,automatic_retry=False)
checks=[];m.validate_authority(a,'1'*64,'2'*64);checks.append('exact synthetic one-time authority accepted without execution')
for key,value in [('approved',False),('direct_human_reply_received',False),('scope','full_sequence'),('execution_contract_SHA','0'*64),('entry_SHA','0'*64),('attempts',2),('sequence','0002'),('seed',3407),('event_ordinal',11),('components',1),('masked_component',14),('search_budget',1024),('action_budget',8192),('semantic_ATOL_RTOL',[1e-7,1e-7]),('baseline_generated_parity_required_before_control',False),('common_legal_action_domain_retained',False),('late_action_recovery_allowed',False),('raw_support_residual_and_source_costs_retained',False),('no_GT_model_9D_or_full_sequence_execution',False),('no_new_CPU_RAM_thread_affinity_GPU_limits',False),('existing_processes_and_failed_results_preserved',False),('automatic_retry',True)]:
 b=copy.deepcopy(a);b[key]=value
 try:m.validate_authority(b,'1'*64,'2'*64)
 except AssertionError:checks.append(key+' alteration rejected')
 else:raise AssertionError(key)
assert not (P/'control-once').exists();assert not any(k in __import__('sys').modules for k in ('torch','numpy'));checks.append('real attempt absent and numerical runtimes not loaded')
def ref(f):
 b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
r=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_generated_control_once_authority_software_controls_v1',passed=len(checks),checks=checks,entry=ref(P/'run_control_once.py'),collector=ref(P/'collect_control_once.py'),real_numeric_or_counterfactual_executed=False)
with (P/'once-authority-controls.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),real_case_executed=False)))
