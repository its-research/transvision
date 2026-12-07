"""Synthetic authority/report tamper controls only, no SQL or real numeric calls."""
from pathlib import Path
import copy,importlib.util,json
H=Path(__file__).absolute().parent
def load(n):
 s=importlib.util.spec_from_file_location('fixture_'+n,H/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
entry=load('compare_once');reader=load('independent_readback')
g=dict(approved=True,direct_human_reply_received=True,scope=entry.SCOPE,execution_count=1,automatic_retry=False,manifest_SHA256='a'*64,database_SHA256=entry.DB_SHA,events=20,labels_per_phase=17307,semantic_ATOL_RTOL=[1e-8,1e-8],no_new_resource_caps=True,no_GPU_disabling=True,existing_tasks_preserved=True,running_worker_switch_authorized=False)
cases=[]
def reject(n,fn):
 try:fn()
 except (AssertionError,ValueError,KeyError):cases.append(dict(case=n,rejected=True));return
 raise AssertionError('tamper not rejected: '+n)
entry.validate_authority(g,'a'*64);cases.append(dict(case='original_scope_accepted',passed=True))
for key,val in [('approved',False),('direct_human_reply_received',False),('execution_count',2),('execution_count',True),('scope','idle_wait_previous_used_scope'),('manifest_SHA256','b'*64),('database_SHA256','c'*64),('events',19),('labels_per_phase',17306),('semantic_ATOL_RTOL',[1e-6,1e-6]),('automatic_retry',True),('no_new_resource_caps',False),('no_GPU_disabling',False),('existing_tasks_preserved',False),('running_worker_switch_authorized',True)]:
 x=copy.deepcopy(g);x[key]=val;reject('grant_'+key+'_'+str(val),lambda:entry.validate_authority(x,'a'*64))
bn=dict(database_sha256=entry.DB_SHA,events=20,labels=17307,atol=1e-8,rtol=1e-8,kind='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2',actual_selected_operations=10,actual_selected_charged_steps=20,operation_kinds={'probe':17307},unique_raw_witnesses=25,max_abs_error=1e-10,elapsed_seconds=1.0)
for k in reader.RAW_FLAGS:bn[k]=True
for k in ('actual_dataset_and_full_causal_trajectory_accepted','full_real_teacher_target_admission','learned_Stage2_complete','paper_performance_complete','formal_interval_certificate'):bn[k]=False
bt=copy.deepcopy(bn);bt['kind']='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2'
for k in reader.TRAJECTORY_FLAGS:bt[k]=True
c=dict(kind='unqualified_teacher_single_numeric_pass_source_candidate_v1',events=20,labels=17307,original_semantic_ATOL_RTOL=[1e-8,1e-8],guard_pass_alone_is_numerical_acceptance=False,full_real_cohort_qualified=False,active_task_switch_authorized=False,original_numeric_function_restored=True,original_numeric_source_SHA256='686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78',original_trajectory_source_SHA256='6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b',raw_SQL_guard_pass={k:bn[k] for k in ('database_sha256','events','labels','actual_selected_operations','actual_selected_charged_steps','operation_kinds','unique_raw_witnesses')},trajectory_report=copy.deepcopy(bt),request_and_recomputed_result_join=dict(ordered_input_requests=17307,original_numeric_calls=17307,complete_ordered_request_stream_consumed=True,numeric_result_lookup_cache=False,tree_validation_lookup_cache=False,max_abs_error=1e-10,operation_kinds={'probe':17307},unique_raw_witnesses=25))
reader.validate_results(bn,bt,c);cases.append(dict(case='complete_structural_relation',passed=True))
for key,val in [('guard_pass_alone_is_numerical_acceptance',True),('full_real_cohort_qualified',True),('active_task_switch_authorized',True),('original_numeric_function_restored',False),('original_numeric_source_SHA256','f'*64),('labels',17306),('original_semantic_ATOL_RTOL',[1e-6,1e-6])]:
 x=copy.deepcopy(c);x[key]=val;reject('relation_'+key,lambda:reader.validate_results(bn,bt,x))
for key,val in [('ordered_input_requests',17306),('original_numeric_calls',17306),('complete_ordered_request_stream_consumed',False),('numeric_result_lookup_cache',True),('tree_validation_lookup_cache',True),('max_abs_error',0.0),('unique_raw_witnesses',24),('operation_kinds',{'probe':1})]:
 x=copy.deepcopy(c);x['request_and_recomputed_result_join'][key]=val;reject('join_'+key,lambda:reader.validate_results(bn,bt,x))
x=copy.deepcopy(c);x['raw_SQL_guard_pass']['actual_selected_charged_steps']=21;reject('raw_outer_guard_charge_mismatch',lambda:reader.validate_results(bn,bt,x))
x=copy.deepcopy(c);x['trajectory_report']['all_probe_operations_and_charged_steps_reconstructed']=False;reject('complete_trajectory_flag_mismatch',lambda:reader.validate_results(bn,bt,x))
x=copy.deepcopy(c);x['raw_SQL_guard_pass']['max_abs_error']=0;reject('placeholder_raw_numeric_summary_export',lambda:reader.validate_results(bn,bt,x))
reject('duplicate_json_keys',lambda:reader.strict('{"events":20,"events":20}'))
reject('nonfinite_json',lambda:reader.strict('{"error":NaN}'))
print(json.dumps(dict(controls=cases,control_count=len(cases),real0087_or_model_or_SQL_executed=False,full_numeric_equivalence_proven=False)))
