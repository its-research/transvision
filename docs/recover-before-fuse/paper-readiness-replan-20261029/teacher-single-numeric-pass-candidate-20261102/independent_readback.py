"""Independent report/complete binary stream reader for NEW full0087 control.
No numerical calls and no reinterpretation of a guard-only pass as acceptance.
"""
from pathlib import Path
import argparse,datetime,hashlib,json
DB='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
N=17307
RAW_FLAGS=['all_raw_probe_root_support_and_exclusive_mass_verified','all_18_features_and_signed_targets_independently_recomputed','all_probe_operations_and_charged_steps_reconstructed']
TRAJECTORY_FLAGS=RAW_FLAGS+['all_initial_live_states_and_archived_prefix_counts_reconstructed','all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed','all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed']
def strict(raw):
 def pairs(rows):
  d={}
  for k,v in rows:assert k not in d;d[k]=v
  return d
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def validate_results(bn,bt,c):
 for x in (bn,bt):
  assert x['database_sha256']==DB and x['events']==20 and x['labels']==N
  assert x['atol']==x['rtol']==1e-8
  for k in RAW_FLAGS:assert x[k] is True
  for k in ('actual_dataset_and_full_causal_trajectory_accepted','full_real_teacher_target_admission','learned_Stage2_complete','paper_performance_complete','formal_interval_certificate'):assert x[k] is False
 assert bn['kind']=='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2'
 assert bt['kind']=='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2'
 for k in TRAJECTORY_FLAGS:assert bt[k] is True
 assert c['kind']=='unqualified_teacher_single_numeric_pass_source_candidate_v1'
 assert c['events']==20 and c['labels']==N and c['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
 assert c['guard_pass_alone_is_numerical_acceptance'] is False
 assert c['full_real_cohort_qualified'] is False and c['active_task_switch_authorized'] is False
 assert c['original_numeric_function_restored'] is True
 assert c['original_numeric_source_SHA256']=='686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
 assert c['original_trajectory_source_SHA256']=='6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b'
 guard=c['raw_SQL_guard_pass']
 assert set(guard)=={'database_sha256','events','labels','actual_selected_operations','actual_selected_charged_steps','operation_kinds','unique_raw_witnesses'}
 for k,v in guard.items():assert bn[k]==v
 joined=c['request_and_recomputed_result_join']
 assert joined['ordered_input_requests']==joined['original_numeric_calls']==N
 assert joined['complete_ordered_request_stream_consumed'] is True
 assert joined['numeric_result_lookup_cache'] is False and joined['tree_validation_lookup_cache'] is False
 assert joined['max_abs_error']==bn['max_abs_error']
 assert joined['operation_kinds']==bn['operation_kinds'] and joined['unique_raw_witnesses']==bn['unique_raw_witnesses']
 orig={k:v for k,v in bt.items() if k!='elapsed_seconds'}
 candidate={k:v for k,v in c['trajectory_report'].items() if k!='elapsed_seconds'}
 assert orig==candidate,'Complete trajectory result differs, not merely its count'
 return dict(events=20,labels_per_phase=N,original_raw_SQL_guards_and_numeric_results_joined=True,complete_trajectory_return_equal_except_elapsed=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--manifest-sha256',required=True);a=ap.parse_args()
 assert sha(a.manifest)==a.manifest_sha256;m=strict(a.manifest.read_bytes());H=Path(__file__).absolute().parent
 for n,pin in m['candidate_files'].items():assert Path(n).name==n and sha(H/n)==pin
 out=a.output;assert out==Path('/output/once')
 terminal=strict((out/'terminal.json').read_bytes());assert terminal['status']=='numeric_stages_completed_pending_independent_readback'
 phases=['baseline-numeric','baseline-trajectory','candidate'];assert [v['phase'] for v in terminal['stages']]==phases
 assert all(v['exit_code']==0 for v in terminal['stages']) and terminal['independent_readback_complete'] is False
 start=strict((out/'parent-start.json').read_bytes());assert start['manifest_SHA256']==a.manifest_sha256 and start['automatic_retry'] is False
 reports={p:strict((out/(p+'-report.json')).read_bytes()) for p in phases}
 for p,r in reports.items():
  assert r['phase']==p and r['events']==20 and r['labels']==N
  assert r['original_floating_point_source_unchanged'] is True and r['formal_same_resource_repeats'] is False
  assert r['tree_rewrite_proof']['reverse_transform_full_AST_equals_original'] is True
  for suffix,key in [('requests','requests_SHA256'),('results','results_SHA256')]:
   q=out/(p+'-'+suffix+'.bin');assert q.stat().st_size==32*N and sha(q)==r[key]
 proof=validate_results(reports['baseline-numeric']['result'],reports['baseline-trajectory']['result'],reports['candidate']['result'])
 for suffix in ['requests','results']:
  streams=[(out/(p+'-'+suffix+'.bin')).open('rb') for p in phases]
  try:
   for i in range(N):
    values=[s.read(32) for s in streams];assert len(values[0])==32 and values[0]==values[1]==values[2],(suffix,i+1)
   assert all(s.read(1)==b'' for s in streams)
  finally:
   for s in streams:s.close()
 aggregates=[reports[p]['label_result_aggregate_sha256'] for p in phases];assert len(set(aggregates))==1
 assert aggregates[0]==reports['candidate']['result']['request_and_recomputed_result_join']['complete_result_stream_sha256']
 baseline=sum(v['subprocess_wall_seconds'] for v in terminal['stages'][:2]);candidate=terminal['stages'][2]['subprocess_wall_seconds']
 files=[dict(name=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.iterdir()) if p.is_file()]
 result=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),qualification=proof,
  complete_ordered_input_and_result_byte_equality_all3_passes=True,baseline_end_to_end_wall_seconds=baseline,candidate_end_to_end_wall_seconds=candidate,
  observed_wall_reduction_fraction=1-candidate/baseline,baseline_CPU_seconds=sum(reports[p]['CPU_seconds'] for p in phases[:2]),candidate_CPU_seconds=reports['candidate']['CPU_seconds'],
  peak_process_RSS_KiB={p:reports[p]['process_peak_RSS_KiB'] for p in phases},files=files,
  original_semantic_ATOL_RTOL=[1e-8,1e-8],new_scientifically_qualified_sequences=0,
  full46_qualified=False,existing_tasks_modified=False,formal_three_repeat_same_resource_benchmark=False,live_worker_switch_authorized=False,
  independent_reader_SHA256=sha(__file__),manifest_SHA256=a.manifest_sha256)
 with (out/'complete-pair-readback.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
