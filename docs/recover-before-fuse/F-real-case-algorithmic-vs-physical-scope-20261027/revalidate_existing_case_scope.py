"""Re-read existing supplied-train recovery evidence. No new oracle execution or GT matching."""
from pathlib import Path
import datetime,hashlib,json,math
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';P=Path(__file__).resolve().parent
GOAL=Path('/Users/lbin/.codex/attachments/fe7b3ffd-6692-4c11-8198-014dbd00c8f7/goal-objective.md')
CASES=[('protocol-eligible-real-train-witness-0001-135-20261025','aac12d87187fc9f6cc3a243033e293f96194a7dea3a7bba5b434d743652103f1'),('seed3407-protocol-eligible-witness-0001-16-20261025','a9730b6662438ac1b1bf30fbe221a28633306d7c4ecac303a26137a7a8b82102')]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not __import__('sys').flags.optimize
 files={}
 def read(p,pin):
  p=Path(p);before=p.stat();assert p.is_file() and sha(p)==pin
  after=p.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
  files[str(p)]={'bytes':after.st_size,'sha256':pin};return p
 rows=[]
 for folder,index_sha in CASES:
  root=B/folder;index_path=read(root/'complete-limited-case-evidence-index.json',index_sha);index=json.loads(index_path.read_bytes())
  for record in index['source_snapshots']:
   path=record['snapshot'] if 'snapshot' in record else record['path'];read(path,record['sha256'])
  for record in index['evidence']:read(record['path'],record['sha256'])
  witness_path=root/'independent-frontier-to-output-witness.json';w=json.loads(witness_path.read_bytes())
  for record in w['upstream_pins']:read(record['path'],record['sha256'])
  read(w['upstream_sequence_report'],w['upstream_sequence_report_sha256'])
  comparison_path=root/'same-state-branch-comparison/independent-same-state-output-comparison.json';c=json.loads(comparison_path.read_bytes())
  assert c['witness_sha256']==sha(witness_path)
  assert w['prior_frontier_cover_count']>=1 and w['prior_residual_region']['region_recipe']=='prefix_region_minus_retained_terminal_classes_v1'
  for key in ['old_output_and_active_identity_class_absence_independently_checked','current_raw_support_and_source_frame_exclusivity_checked','unchanged_config_and_no_rescore_in_records','old_audit_and_prediction_hash_chain_retained','current_emission_contains_recovered_root_identity','original_database_byte_SHA_unchanged','supplied_train_frontier_to_current_legal_output_witness']:assert w[key] is True
  assert w['previous_decision_us']<w['current_decision_us'] and w['current_complete_class_discovery_us']<=w['current_decision_us']
  assert w['changed_old_identity_assignments'] and any(r['recovered_identity_present_in_current_emission'] for r in w['changed_old_identity_assignments'])
  assert c['atol']==c['rtol']==1e-8 and c['selected_output_matches_original_emission_at_original_tolerance'] is True
  assert c['selected_handle']==w['selected_current_handle'] and c['component']==w['component'] and c['decision_us']==w['current_decision_us']
  assert c['selected_only_track_ids'] or any(not x['within_original_tolerance'] for x in c['common_identity_state_comparisons'])
  assert c['original_database_unchanged'] is True and c['full_replay_repeated'] is False and c['neural_model_repeated'] is False and c['benchmark_or_same_resource_claim'] is False
  assert w['real_identity_risk_improvement_accepted'] is False and w['same_resource_comparison_accepted'] is False and w['full_F_accepted'] is False
  delta=index['selected_minus_control_distance_sum_m'] if 'selected_minus_control_distance_sum_m' in index else index['selected_minus_control_distance_m'];assert math.isfinite(delta)
  rows.append({'seed':w['seed'],'sequence':w['sequence'],'component':w['component'],'current_event':w['current_event'],'previous_event':w['previous_event'],'prior_frontier_cover_count':w['prior_frontier_cover_count'],'old_output_and_active_class_absence_verified':True,'changed_old_assignment_records':len(w['changed_old_identity_assignments']),'current_output_changed_under_same_state_conditional_comparison':True,'selected_handle':c['selected_handle'],'saved_fallback_control_handle':c['control_handle'],'selected_and_control_component_output_counts':[c['selected_outputs'],c['control_outputs']],'original_ATOL':c['atol'],'original_RTOL':c['rtol'],'selected_fresh_to_stored_max_absolute_error':c['max_selected_to_stored_absolute_error'],'conditional_selected_minus_control_distance_m':delta,'full_alternate_trajectory_executed':False,'physical_identity_correctness_or_advantage_proven':False,'official_metric_or_same_resource_advantage_proven':False,'scope':'Existing supplied train case only; original selection retained; no frequency or held-out generalization claim'})
 annotation=D/'F-fixed-real-witness-annotation-premises-20261027/fixed-two-witness-annotation-windows-once.json';read(annotation,'200748bbb5ee79839a6179e890f99d8470bb589442a584c70e40ac6068c9c431')
 result={'at':datetime.datetime.now().astimezone().isoformat(),'goal_objective_sha256':sha(GOAL),'requirement_interpretation':'The goal requires a branch previously only covered by the frontier to affect a current legal decision. GT disappearance is not added as a prerequisite for that computational lineage statement. Physical visibility/occlusion and true identity-risk or overall tracking benefit are separate stronger claims.','source_and_evidence_full_byte_readbacks':files,'cases':rows,'existing_supplied_train_algorithmic_lineage_cases_revalidated':2,'same_state_output_arithmetic_existing_original_tolerance_preserved':True,'GT_disappearance_required_for_algorithmic_lineage':False,'GT_annotation_presence_in_prior_window_does_not_refute_algorithmic_frontier_recovery':True,'new_numeric_oracle_or_replay_executed':False,'new_GT_matching_or_inference_input':False,'new_scientific_acceptance_added':False,'physical_occlusion_crossing_or_identity_advantage_proven':False,'full_F_accepted':False,'full_A_K_complete':False,'remaining':['Full required event/counterexample matrix and its exact-model scope','Real physical crossing/occlusion explanations only where separately evidenced','Executed paired alternatives and aggregate quality/cost evidence for claimed benefit','Complete G/H/I comparisons and all-seed K evidence; preserve negative geometric case']}
 with (P/'existing-real-case-requirement-and-claim-scope.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps({'source_files_fully_read_back':len(files),'existing_algorithmic_cases':2,'numerical_reexecution':False,'GT_absence_not_added_as_algorithmic_gate':True,'conditional_geometry_deltas_m':[r['conditional_selected_minus_control_distance_m'] for r in rows],'full_F_accepted':False}))
if __name__=='__main__':main()
