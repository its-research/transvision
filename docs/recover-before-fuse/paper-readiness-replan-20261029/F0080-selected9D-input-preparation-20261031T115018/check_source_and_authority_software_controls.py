from pathlib import Path
import json,hashlib,datetime,importlib.util,ast,copy
import numpy as np
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');D=Path((P/'current-F0080-selected9D-preparation-path.txt').read_text().strip())
def ref(f):
 f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,v):
 f=D/n;f.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');return ref(f)
for name in ['run_selected_state_pair_once.py','collect_selected_state_pair_once.py']:ast.parse((D/name).read_bytes())
spec=importlib.util.spec_from_file_location('entry_software_only',D/'run_selected_state_pair_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=dict(approved=True,direct_human_reply_received=True,scope='F0080_event10_original_selected_action_fresh9D_pair_once',contract_SHA='synthetic-contract',entry_SHA='synthetic-entry',attempts=1,sequence='0080',seed=1337,event=10,components=7,observations=261,semantic_ATOL_RTOL=[1e-8,1e-8],baseline_all_original_outputs_pass_first=True,original_fresh_oracle_unmodified=True,raw_support_and_selected_actions_frozen=True,no_search_or_model_or_GT_or_full_sequence_execution=True,no_new_CPU_RAM_thread_affinity_GPU_limits=True,preserve_existing_tasks_and_failed_results=True,automatic_retry=False)
m.validate_authority(base,'synthetic-contract','synthetic-entry');checks=['in_memory_software_fixture_valid_no_real_authority_written']
for key,value in [('approved',False),('direct_human_reply_received',False),('scope','wrong'),('contract_SHA','wrong'),('entry_SHA','wrong'),('attempts',2),('event',9),('components',1),('observations',188),('semantic_ATOL_RTOL',[1e-4,1e-4]),('baseline_all_original_outputs_pass_first',False),('original_fresh_oracle_unmodified',False),('raw_support_and_selected_actions_frozen',False),('no_search_or_model_or_GT_or_full_sequence_execution',False),('no_new_CPU_RAM_thread_affinity_GPU_limits',False),('preserve_existing_tasks_and_failed_results',False),('automatic_retry',True)]:
 bad=copy.deepcopy(base);bad[key]=value
 try:m.validate_authority(bad,'synthetic-contract','synthetic-entry')
 except AssertionError:checks.append('rejected_'+key)
 else:raise AssertionError('invalid authority accepted '+key)
class Oracle:
 np=np
 @staticmethod
 def close(a,b):
  assert np.allclose(a,b,atol=1e-8,rtol=1e-8)
row=dict(track_id='synthetic',class_label='car',mean=[0.]*9,covariance=np.eye(9).tolist(),score=.7)
assert m.compare([row],[row],Oracle,True)['max_abs_error']==0;checks.append('exact_synthetic_baseline')
near=copy.deepcopy(row);near['mean'][0]=1e-9;assert m.compare([near],[row],Oracle,True)['all_common_values_within_original_tolerance'];checks.append('original_semantic_tolerance_retained')
far=copy.deepcopy(row);far['mean'][0]=1e-3
try:m.compare([far],[row],Oracle,True)
except AssertionError:checks.append('strict_baseline_mismatch_rejected')
else:raise AssertionError('baseline mismatch accepted')
assert m.compare([far],[row],Oracle,False)['changed_common_above_original_tolerance'];checks.append('control_difference_valid_outcome')
assert m.compare([],[row],Oracle,False)['missing']==['synthetic'];checks.append('control_missing_output_reported_not_failure')
assert not (D/'state-pair-once').exists();checks.append('real_attempt_not_started')
proof=save('source-and-authority-software-controls.json',dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,real9D_or_model_or_GT_or_search_execution=False,synthetic_authority_never_written=True))
inputs=json.loads((D/'bounded-original-source-inputs.json').read_bytes())
contract=dict(kind='F0080_selected_action_fresh9D_pair_execution_contract_v1',sequence='0080',seed=1337,event=10,components=7,observations=261,source_inputs=ref(D/'bounded-original-source-inputs.json'),code=dict(entry=ref(D/'run_selected_state_pair_once.py'),collector=ref(D/'collect_selected_state_pair_once.py'),original_fresh_oracle=inputs['fresh_oracle']),baseline_original_all_outputs_required_before_control=True,original_semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL_inherited_only=[1e-4,1e-4],search256_action4096_reused_not_reexecuted=True,only_selected9D_pair_no_GT_model_full_sequence_or_native_metric=True,no_new_resource_caps_or_GPU_mask=True,fresh_resource_and_source_identity_admission_required=True,shared_host_wall_not_formal_resource_evidence=True,unchanged_or_different_outputs_both_valid_outcomes=True,automatic_retry=False)
cp=save('execution-contract.json',contract)
ready=save('held-selected9D-pair-ready.json',dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_selected9D_pair_held_ready_v1',source_inputs=contract['source_inputs'],contract=cp,entry=contract['code']['entry'],collector=contract['code']['collector'],controls=proof,software_controls=len(checks),staged_database=inputs['staged_database'],all7_exact_original_prefix_raw_observation_factor_cells_prepared=True,actual_real_state_pair_attempts=0,specific_human_authorization_required=True,prior_full7_control_explicitly_excluded9D=True,GT_model_search_and_full_sequence_not_authorized_by_this_candidate=True,full_F_H_I_K_A_K_accepted=False))
print(json.dumps(dict(root=str(D),controls=len(checks),ready=ready,entry=contract['code']['entry'],real_numerical_execution=False),ensure_ascii=False))
