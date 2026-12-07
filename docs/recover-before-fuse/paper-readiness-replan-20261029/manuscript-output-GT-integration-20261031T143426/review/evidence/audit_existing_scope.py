"""Rehash accepted component receipts and distinguish them from full G/H/I claims.

No replay, oracle, metric, GT, selection or model execution. Historical raw DBs
are not reread; their already accepted SHA bindings are retained as prior evidence.
"""
from pathlib import Path
import collections,datetime,hashlib,json
P=Path(__file__).resolve().parent
UNIT=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json')
BINDING=P.parents[1]/'V2V-qualified-native-evaluation-inputs-20261027/qualified-five-frame-bindings-once/evaluation-input-identity-and-gaps.json'
FORMAL=Path('/Users/lbin/thesis/tracking/recover-before-fuse/experiments.md')
def ref(p):
 p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def grid_check(units):
 assert len(units)==81
 seeds={1337,2027,3407};delays={0,100000,200000};sequences={u['sequence_id'] for u in units};assert len(sequences)==9
 keys=[(u['seed'],u['delay_us'],u['sequence_id']) for u in units]
 assert len(set(keys))==81 and set(keys)=={(s,d,q) for s in seeds for d in delays for q in sequences}
 assert sum(u['events'] for u in units)==17937 and sum(u['expected_original_factor_rows'] for u in units)==2084455
 assert all(len(u['event_indices'])==len(set(u['event_indices']))==u['events'] for u in units)
 return dict(seeds=sorted(seeds),delay_us=sorted(delays),sequences=sorted(sequences))
def bind_case(unit,case,raw,factors):
 assert (raw['seed'],raw['sequence_id'],raw['delay_us'])==(unit['seed'],unit['sequence_id'],unit['delay_us'])
 assert raw['database_sha256']==case['database_sha256']==factors['database_sha256']
 assert raw['checkpoint_sha256']==factors['checkpoint_sha256']==unit['checkpoint_sha256']
 assert raw['cache_manifest_sha256']==unit['cache_manifest_sha256'] and raw['schedule_sha256']==unit['full_schedule_sha256']
 assert raw['frozen_configuration_sha256']==unit['configuration_sha256']
 assert raw['complete_original_sequence'] and raw['events']==raw['original_sequence_events']==unit['events']
 assert raw['rows']==factors['rows']==unit['expected_original_factor_rows']
 assert raw['atol']==raw['rtol']==1e-8 and factors['atol']==factors['rtol']==1e-4
 assert raw['all_203_features_and_world_state_values_bound_to_raw_cache'] and raw['all_contexts_bound_to_exact_first_arrival_history']
 assert factors['independent_logits_and_factors_recomputed'] and factors['raw_report_sha256']==case['reports']['raw']['sha256']
 assert raw['full_tracker_accepted'] is factors['full_tracker_accepted'] is False

def main():
 assert ref(UNIT)['sha256']=='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
 assert ref(FORMAL)['sha256']=='16236bc58ef4008668f89e9930d1789d22f4c7ce3afdc863e59588cd2707abcd'
 unitplan=json.loads(UNIT.read_bytes());units=unitplan['units'];axes=grid_check(units);by={(u['seed'],u['delay_us'],u['sequence_id']):u for u in units}
 binding=json.loads(BINDING.read_bytes());join=binding['exact_six_check_case_join'];assert join['partial_subset_only'] and not join['full81_accepted'] and not join['independent_metrics_complete'] and not join['same_resource_comparisons_complete']
 assert not binding['native_metric_engine_executed'] and not binding['full_native_input_admission_passed'] and not binding['full_G_or_K_accepted']
 index=Path(join['index']);assert ref(index)['sha256']==join['index_sha256'];original_index=json.loads(index.read_bytes())
 projected=[]
 names={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
 for case in original_index['cases']:
  assert set(case)=={'seed','sequence_id','delay_us','database'}|names
  projected.append(dict(seed=case['seed'],sequence_id=case['sequence_id'],delay_us=case['delay_us'],database_sha256=case['database']['sha256'],reports={k:case[k] for k in names}))
 assert projected==join['cases']
 assert len(join['cases'])==5 and join['counts']==dict(cases=5,events=783,rows=81275,potential_entries=702875)
 scope_rows=[];source_refs=[];accepted=set()
 native_by={(c['seed'],c['delay_us'],c['sequence_id']):c for c in binding['qualified_cases']}
 for case in join['cases']:
  key=(case['seed'],case['delay_us'],case['sequence_id']);assert key not in accepted and key in by;accepted.add(key);reports={}
  assert set(case['reports'])=={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
  for name,pin in case['reports'].items():
   actual=ref(pin['path']);assert actual['sha256']==pin['sha256'];source_refs.append(dict(role=name,**actual));reports[name]=json.loads(Path(pin['path']).read_bytes())
  bind_case(by[key],case,reports['raw'],reports['factors'])
  for name in ['structure','causal','fresh_state','conditional_action_search']:
   r=reports[name];assert r['binding']['database_sha256']==case['database_sha256'] and r['full_tracker_accepted'] is False
   assert r['result']['events']==by[key]['events']
  native=native_by[key];pin=native['plan'];assert ref(pin['path'])['sha256']==pin['sha256'];plan=json.loads(Path(pin['path']).read_bytes());assert plan['fixture'] is False and plan['configuration']['method']=='rbf' and plan['configuration']['allocation']=='bound'
  actual_configuration_SHA=hashlib.sha256(json.dumps(plan['configuration'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  scope_rows.append(dict(seed=key[0],delay_us=key[1],sequence_id=key[2],native_sequence_id=native['native_sequence_id'],events=by[key]['events'],factor_rows=reports['factors']['rows'],predictions=native['predictions_count'],database_sha256=case['database_sha256'],six_independent_component_report_SHAs_verified=True,actual_production_method='rbf',actual_allocation='bound',frozen_experiment_configuration_sha256=by[key]['configuration_sha256'],stored_plan_configuration_sha256=actual_configuration_SHA,configuration_representations_not_interchangeable=True,original_admission_adapter_sha256=reports['raw']['admission_adapter_sha256'],native_metric_accepted=False,learned_priority_method_accepted=False,formal_same_resource_comparison_accepted=False))
 assert sum(c['events'] for c in scope_rows)==783 and sum(c['factor_rows'] for c in scope_rows)==81275 and sum(c['predictions'] for c in scope_rows)==217879
 cohorts=[]
 for seed in axes['seeds']:
  for delay in axes['delay_us']:
   rows=[u for u in units if u['seed']==seed and u['delay_us']==delay];present=[u for u in rows if (seed,delay,u['sequence_id']) in accepted]
   cohorts.append(dict(seed=seed,delay_us=delay,planned_sequences=9,expected_events=sum(u['events'] for u in rows),verified_scoped_sequences=len(present),full9_sequence_cohort_qualified=len(present)==9))
 assert sum(c['full9_sequence_cohort_qualified'] for c in cohorts)==0
 methods=[('strong_single_agent','seed multiplicity must follow actually used learned modules; prove independence before one deterministic control'),('geometric_fusion','same source budgets and causal motion; seed independence requires binding proof'),('learned_plus_CI','all3trained seeds'),('JPDA','all3shared learned potentials when used; separate method row'),('PKF','all3shared learned potentials when used; separate method row'),('MHT','all3shared learned potentials; full cost curve and train-frozen width'),('same_potential_Top_K','all3shared learned potentials; train-frozen supported K'),('irrecoverable_graph','all3shared learned potentials; matched action/support contract'),('deterministic_recoverable_expansion','deterministic expansion using learned potentials still carries their3model seeds'),('learned_priority_full_method','matching support-domain teachers, all3priority checkpoints, independent runtime ranking and learned replay')]
 required=[dict(method=m,seed_rule=s,datasets=['SPD_train_to_seen_val_car','V2V_official_train_to_official_test_merged_vehicle'],full_final_row_qualification_supplied_by_the_5_bound_units=False,partial_bound_component_evidence_available=(m=='deterministic_recoverable_expansion'),final_prediction_and_metric_artifact=None) for m,s in methods]
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='G_H_I_evidence_grain_and_full_method_boundary_v1',formal_contract=ref(FORMAL),unit_plan=ref(UNIT),native_input_binding=ref(BINDING),qualified_six_scope_index=ref(index),units_axes=axes,planned_units=81,unique_key=['seed','delay_us','sequence_id'],independent_method_axis_present=False,scoped_numeric_qualified_units=5,remaining_units_without_accepted_receipts_in_this_join=76,qualified_scope_rows=scope_rows,seed_delay_cohorts=cohorts,verified_complete9sequence_cohorts=0,all30_scope_reports_currently_rehashed=source_refs,raw_database_bytes_not_rehashed_this_audit=True,qualified_data_proof_reused_not_rerun=True,all_accepted_production_allocations='bound',not_a_learned_priority_full_method_result=True,all_G_main_table_method_families_required=required,method_table_row_count_not_experiment_count=True,I0_train_selection_freeze_required_before_formal_G_H=True,I0_qualified_freeze_evidence_supplied=None,restricted_support_H_requires_own_matched_teachers=True,I1_at_least3_isolated_repetitions_after_freeze=True,shared_execution_timing_ineligible_for_I1=True,native_input_blockers=dict(missing_sequences_first_seed_delay_cohort=4,pose_rigid_rejections_complete1993=len(binding['original_pose_check_rejections_all1993']),native_converter_metric_gate_unchanged=True,native_metric_engine_executed=False),formal_G_accepted=False,formal_H_accepted=False,formal_I_accepted=False,publication_ready=False,new_scientific_acceptance=False,oracle_or_metric_or_model_execution=False,GT_read=False,test_selection_performed=False,live_process_mutations=0,no_config_or_tolerance_changed=True)
 assert report['native_input_blockers']['pose_rigid_rejections_complete1993']==354
 with (P/'source-bound-full-method-scope-audit.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(scoped_units=5,planned_units=81,verified_complete_cohorts=0,required_method_families=len(required),scope_report_SHA_checks=30,new_scientific_acceptance=False)))
if __name__=='__main__':main()
