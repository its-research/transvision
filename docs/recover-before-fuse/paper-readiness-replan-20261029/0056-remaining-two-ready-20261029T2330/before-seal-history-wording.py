"""Update evidence references with a retained pre-update ledger; no experiments."""
from pathlib import Path
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / 'full-A-K-post-optimized-audit-reconciliation-20261021.json'


def ref(path):
    path = Path(path)
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def main():
    plan_path = HERE / 'publication-readiness-plan.json'
    plan = json.loads(plan_path.read_bytes())
    keys = ['goal_source', 'formal_contract', 'current_evidence_audit', 'live_evidence',
            'source_transfer_admission', 'native_integration_candidate']
    for key in keys:
        assert ref(plan[key]['path']) == plan[key], key
    for key in ['V2V_capacity_observer', 'V2V_single_failed_transaction', 'Long_SCOPE_primary_asset_recheck',
                'M3_attempt_identity', 'M3_single_BLAS_execution_contract']:
        value = plan['continuation_preparation'][key]
        assert ref(value['path']) == value, key
    continuation = plan.get('post_live_continuation')
    if continuation:
        for key in ['pointer', 'terminal_0010', 'source_rank5', 'cache_decision']:
            value = continuation[key]
            assert ref(value['path']) == value, key
        if 'current_source_transfer' in continuation:
            value=continuation['current_source_transfer']
            assert ref(value['path'])==value
        for value in continuation.get('completed_source_batches',[]):
            assert ref(value['path'])==value
    if 'prefix_JSON_control' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['prefix_JSON_control']
        assert ref(value['path'])==value
    if 'per_tree_jumps_control' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['per_tree_jumps_control']
        assert ref(value['path'])==value
    if '0010_source_bound_parser_retry' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['0010_source_bound_parser_retry']
        assert ref(value['path'])==value
    if 'F_fixed_case_support' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['F_fixed_case_support']
        assert ref(value['path'])==value
        for value in plan['local_finite_support_evidence']:
            assert ref(value['path'])==value
    if 'teacher3407_structure_control' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_structure_control']
        assert ref(value['path'])==value
        observation=json.loads(Path(value['path']).read_bytes())
        for key in ('failure','source_workload','repair'):
            assert ref(observation[key]['path'])==observation[key]
    if 'V2V_pose_source_contract_audit' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['V2V_pose_source_contract_audit']
        assert ref(value['path'])==value
    if 'stage1_all13_tracking_figure' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['stage1_all13_tracking_figure']
        assert ref(value['path'])==value
    if 'priority_source_aware_transition' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_source_aware_transition']
        assert ref(value['path'])==value
    if 'priority_preserved_groups_full_source_format_readback' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_preserved_groups_full_source_format_readback']
        assert ref(value['path'])==value
        audit=json.loads(Path(value['path']).read_bytes())
        assert audit['sequence_count']==46 and audit['source_representation_only']
        assert not audit['full46_teacher_numerical_acceptance'] and not audit['priority_training_admitted']
        assert audit['new_qualified_sequences']==0
    if 'priority_mixed_source_consumer_interface_audit' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_mixed_source_consumer_interface_audit']
        assert ref(value['path'])==value
        interface=json.loads(Path(value['path']).read_bytes())
        assert interface['original_gate_condition_count']==48 and not interface['unchanged_legacy_consumer_directly_compatible']
        assert not interface['priority_training_admitted'] and interface['new_qualified_sequences']==0
    if 'priority_actual_mixed_source_roles' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_actual_mixed_source_roles']
        assert ref(value['path'])==value
        roles=json.loads(Path(value['path']).read_bytes())
        for key in ('entry','source_pins','prior_consumer_audit','input_manifest','original_trainer','original_gate'):
            assert ref(roles[key]['path'])==roles[key]
        assert sum(len(v) for v in roles['actual_runtime_source_files'].values())==260
        for records in roles['actual_runtime_source_files'].values():
            for source in records.values():
                assert ref(source['path'])==source
        assert len(roles['source_role_rejection_controls'])==17 and all(r['rejected'] for r in roles['source_role_rejection_controls'])
        assert len(roles['original_gate_conditions_preserved'])==roles['original_gate_condition_count']==48
        assert len(roles['feature_interface']['FEATURES'])==18
        assert not roles['combined_executed_source_map_created'] and not roles['source_namespace_rewritten']
        assert not roles['training_manifest_created'] and not roles['priority_training_admitted']
        assert not roles['original_gate_conditions_executed_for_full_cohort']
        assert not roles['model_or_numerical_oracle_executed'] and not roles['numerical_acceptance_added']
        assert not roles['unchanged_legacy_consumer_compatible']
    if 'priority_mixed_input_evidence_boundary' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_mixed_input_evidence_boundary']
        assert ref(value['path'])==value
        gate=json.loads(Path(value['path']).read_bytes())
        for key in ('entry','controls','actual0087_evidence'):
            assert ref(gate[key]['path'])==gate[key]
        assert gate['rejection_count']==len(gate['negative_controls_rejected'])==36
        assert not gate['priority_training_admitted'] and not gate['model_or_numeric_oracle_executed']
        assert not gate['full46_real_positive_evidence_available']
        assert not gate['original48_full_consumer_conditions_executed']
        pilot=json.loads(Path(gate['actual0087_evidence']['path']).read_bytes())
        assert pilot['totals']==dict(sequences=1,events=20,groups=2247,labels=17307,factor_rows=442)
        assert pilot['pilot_only'] and not pilot['complete46_input_evidence_joined']
        assert not pilot['training_manifest_created'] and not pilot['priority_training_admitted']
    if 'priority_original_numerical_source_lineage' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_original_numerical_source_lineage']
        assert ref(value['path'])==value
        lineage=json.loads(Path(value['path']).read_bytes())
        assert ref(lineage['entry']['path'])==lineage['entry']
        for record in list(lineage['sources'].values())+list(lineage['original_five_scopes'].values()):
            assert ref(record['path'])==record
        assert lineage['original_helper_function_count']==17 and lineage['numerical_and_assertion_AST_preserved']
        assert len(lineage['original_five_scopes'])==5
        assert len(lineage['source_tamper_controls'])==7 and all(r['rejected'] for r in lineage['source_tamper_controls'])
        assert all(lineage['comparisons'][k]['verify_database_AST_equal_after_only_report_kind_restore'] for k in ('oracle','trajectory'))
        assert not any(lineage[k] for k in ['tolerances_changed','numerical_oracle_executed','model_executed','full46_numerical_evidence_established','priority_training_admitted','old_receipt_kind_fabricated','full_program_equivalence_claimed'])
    if 'priority_portable_preserved_evidence_reader' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['priority_portable_preserved_evidence_reader']
        assert ref(value['path'])==value
        portable=json.loads(Path(value['path']).read_bytes())
        for key in ('controls','catalog','staging'):
            assert ref(portable[key]['path'])==portable[key]
        for source in portable['source_files']:
            assert ref(source['path'])==source
        controls=json.loads(Path(portable['controls']['path']).read_bytes())
        assert controls['same_report_result_after_relocation'] and controls['all_consumption_file_opens_below_relocated_root']
        assert controls['negative_control_count']==len(controls['negative_controls'])==28
        assert controls['all_negative_controls_rejected'] and all(r['rejected'] for r in controls['negative_controls'])
        assert portable['actual0087_totals']==dict(sequences=1,events=20,groups=2247,labels=17307,factor_rows=442)
        assert portable['source_paths_opened']==0 and not portable['original_JSON_bytes_rewritten']
        assert not any(portable[k] for k in ('complete46_real_evidence_available','all_original48_consumer_conditions_executed','Linux_runtime_qualified','priority_training_admitted','numerical_oracle_or_model_executed','publication_or_remote_task_changes'))
    if 'teacher3407_original_five_scope_supplement' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_original_five_scope_supplement']
        assert ref(value['path'])==value
        scope=json.loads(Path(value['path']).read_bytes())
        assert scope['missing_original_scopes']==['runtime_raw_cache203_context','structure','causal','fresh_state','action']
        assert not scope['original_full_six_scope_admission_proven'] and not scope['numeric_or_model_executed']
        assert not scope['full_teacher_admission'] and not scope['priority_training_admitted']
        assert scope['new_qualified_sequences']==0
        request=scope['complete_supplement_request']
        assert len(request['sequences'])==46 and request['semantic_ATOL_RTOL']==[1e-8,1e-8]
        assert request['factor_ATOL_RTOL']==[1e-4,1e-4] and not request['execution_authorized_by_this_record']
        assert not plan['coverage']['teacher3407']['original_complete_six_scope_admission_proven']
        assert not plan['coverage']['teacher3407']['full_teacher_training_admission']
    if 'teacher3407_five_scope_schema_SQL_compatibility' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_five_scope_schema_SQL_compatibility']
        assert ref(value['path'])==value
        compatibility=json.loads(Path(value['path']).read_bytes())
        for key in ('entry','source_scope','versioned_structure'):
            assert ref(compatibility[key]['path'])==compatibility[key]
        for value in compatibility['original_oracles'].values():
            assert ref(value['path'])==value
        assert len(compatibility['finite_software_controls']['cases'])==3
        assert len(compatibility['finite_software_controls']['rejected_mutations'])==5
        assert compatibility['actual_archive_SQL_preparation']['all_original_queries_prepared']
        assert not compatibility['real_numeric_supplement_executed'] and not compatibility['full_teacher_admitted']
        assert not compatibility['execution_authorized_by_this_record']
    if 'teacher3407_original_cache_constructor_binding' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_original_cache_constructor_binding']
        assert ref(value['path'])==value
        context=json.loads(Path(value['path']).read_bytes())
        for key in ('entry','source_scope','original_source_freeze','checkpoint','cache_member_inventory'):
            assert ref(context[key]['path'])==context[key]
        for value in list(context['sources'].values())+context['constructor_read_files']:
            assert ref(value['path'])==value
        assert context['seed3407_original_constructor_passed'] and context['all_named_raw_members_and_sizes_present']
        assert context['events']==7445 and context['sequences']==46 and context['frames']==16338
        assert context['model_rows']==223355
        assert not context['real_frame_feature_recomputation_executed'] and not context['real_database_oracles_executed']
        assert not context['full_teacher_admitted'] and not context['execution_authorized_by_this_record']
    if 'teacher3407_original_five_scope_actual_progress' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_original_five_scope_actual_progress']
        assert ref(value['path'])==value
        actual=json.loads(Path(value['path']).read_bytes())
        assert actual['read_only_snapshot'] and not actual['full46_teacher_admitted']
        assert not actual['priority_training_admitted'] and not actual['source_headers_rewritten']
        assert actual['completed_five_scope_sequences']==len(actual['completed'])
        assert len({r['sequence_id'] for r in actual['completed']})==len(actual['completed'])
        complete_six=[]
        for item in actual['completed']:
            assert ref(item['receipt']['path'])==item['receipt']
            receipt=json.loads(Path(item['receipt']['path']).read_bytes())
            assert receipt['sequence_id']==item['sequence_id'] and not receipt['full46_teacher_admitted']
            assert receipt['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
            assert receipt['original_report_headers_unchanged']
            assert ref(receipt['completion']['path'])==receipt['completion']
            completion=json.loads(Path(receipt['completion']['path']).read_bytes())
            assert completion['all_five_numeric_checks_passed']
            assert completion['scope_order']==['runtime_raw_cache203_context','structure','causal','fresh_state','action']
            for stage in completion['stages'].values():
                assert ref(stage['report']['path'])==stage['report']
            if receipt.get('six_scope_numeric_coverage_for_this_sequence'):
                complete_six.append(item['sequence_id'])
                assert ref(receipt['existing_target_trajectory_factor_report']['path'])==receipt['existing_target_trajectory_factor_report']
        assert complete_six==actual['complete_six_scope_sequence_ids']
        assert complete_six==plan['coverage']['teacher3407']['complete_six_scope_sequence_ids']
        assert len(actual['completed'])+len(actual['remaining_five_scope_sequence_ids'])==46
    if 'teacher3407_original_six_scope_source_join' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_original_six_scope_source_join']
        assert ref(value['path'])==value
        ready=json.loads(Path(value['path']).read_bytes())
        for key in ('entry','controls','pilot_report','original_target_source_check','pilot_five_index'):
            assert ref(ready[key]['path'])==ready[key]
        pilot=json.loads(Path(ready['pilot_report']['path']).read_bytes())
        checks=json.loads(Path(ready['controls']['path']).read_bytes())
        assert pilot['entry']==checks['entry']==ready['entry']
        assert pilot['sequence_count']==1 and pilot['sequences'][0]['sequence_id']=='0087'
        assert pilot['totals']==dict(events=20,labels=17307,factors=442)
        assert pilot['all_six_scopes_complete_for_reported_sequences']
        assert pilot['semantic_ATOL_RTOL']==[1e-8,1e-8] and pilot['factor_ATOL_RTOL']==[1e-4,1e-4]
        assert not pilot['complete46_six_scope_numeric_coverage'] and not pilot['priority_training_admitted']
        assert not pilot['numerical_oracle_reexecuted'] and not pilot['original_report_headers_rewritten']
        assert checks['rejected_count']==len(checks['rejected_wrong_bindings'])==21
        source=json.loads(Path(ready['original_target_source_check']['path']).read_bytes())
        assert source['all_original_per_report_assertions_preserved']==30
        assert source['subset']['sequences']==['0087']
        assert not ready['full46_cohort_join_executed'] and not ready['priority_training_admitted']
    if plan.get('current_bounded_step_record'):
        value=plan['current_bounded_step_record']
        assert ref(value['path'])==value
        assert json.loads(Path(value['path']).read_bytes())==plan['current_bounded_step']
    for value in plan['current_bounded_step'].get('new_evidence',[])+plan['current_bounded_step'].get('current_live_evidence',[]):
        assert ref(value['path'])==value
    if plan['runtime_summary'].get('teacher3407_production_observation'):
        value=plan['runtime_summary']['teacher3407_production_observation']
        assert ref(value['record']['path'])==value['record']
        assert value['platform_observation']==plan['live_evidence']
        assert value['CPU_growth_alone_is_not_valid_computation_proof']
    if plan.get('operating_plan_ref'):
        for key in ('operating_plan_ref', 'operating_plan_markdown_ref'):
            value = plan[key]
            assert ref(value['path']) == value, key
        assert plan['operating_queue'] == plan['execution_queue']
        assert len(plan['goal_levels']) == 3
        assert len({item['id'] for item in plan['execution_queue']}) == len(plan['execution_queue'])
        assert any(item['id'] == 'mainforest2027' for item in plan['execution_queue'])
        assert plan['runtime_summary']['local_process_interruptions']
        assert plan['runtime_summary']['teacher3407_0087_report_control']
    assert [item['package'] for item in plan['packages']] == list('ABCDEFGHIJK')
    assert len(plan['milestones']) == 6
    assert plan['scientific_invariants']['semantic_atol'] == 1e-8
    assert plan['scientific_invariants']['semantic_rtol'] == 1e-8
    assert plan['scientific_invariants']['factor_tolerance'] == 1e-4
    assert not plan['goal_complete'] and not plan['publication_evidence_ready']
    now = datetime.datetime.now().astimezone()
    old = LEDGER.read_bytes()
    saved = HERE / ('reconciliation-before-capacity-preparation-' + now.strftime('%Y%m%dT%H%M%S') + '.json')
    with saved.open('xb') as stream:
        stream.write(old)
    ledger = json.loads(old)
    join = ledger['publication_readiness_full_contract_replan_20261029']
    join.update(at=now.isoformat(), plan=ref(plan_path), readable_plan=ref(HERE/'publication-readiness-plan.md'),
                live_observation=ref(plan['live_evidence']['path']), previous_ledger_backup=ref(saved),
                continuation_preparation=plan['continuation_preparation'])
    if continuation:
        join['post_live_continuation'] = continuation
        ledger['teacher1337_retry0010_terminal_failure_readback_20261029'] = continuation['terminal_0010']
        rank5=json.loads(Path(continuation['source_rank5']['path']).read_bytes())
        if rank5.get('source_complete'):
            ledger.pop('teacher1337_remaining23_rank5_active_source_20261029',None)
            ledger['teacher1337_remaining23_rank5_complete_source_20261029']=continuation['source_rank5']
        else:
            ledger['teacher1337_remaining23_rank5_active_source_20261029']=continuation['source_rank5']
        ledger['teacher1337_remaining23_current_source_transfer_20261029']=continuation.get('current_source_transfer',continuation['source_rank5'])
        ledger['teacher1337_remaining23_completed_source_batches_20261029']=continuation.get('completed_source_batches',[])
        ledger['teacher1337_snapshot_cache_end_to_end_decision_20261029'] = continuation['cache_decision']
    ledger['V2V_capacity_observer_preparation_20261029'] = plan['continuation_preparation']['V2V_capacity_observer']
    ledger['V2V_single_failed_transaction_preparation_20261029'] = plan['continuation_preparation']['V2V_single_failed_transaction']
    ledger['Long_SCOPE_primary_asset_recheck_20261029'] = plan['continuation_preparation']['Long_SCOPE_primary_asset_recheck']
    ledger['M3_attempt_identity_and_source_audit_20261029'] = plan['continuation_preparation']['M3_attempt_identity']
    ledger['M3_single_BLAS_reviewed_execution_contract_20261029'] = plan['continuation_preparation']['M3_single_BLAS_execution_contract']
    if 'prefix_JSON_control' in plan['continuation_preparation']:
        ledger['teacher1337_prefix_JSON_candidate_control_20261029']=plan['continuation_preparation']['prefix_JSON_control']
    if 'per_tree_jumps_control' in plan['continuation_preparation']:
        ledger['teacher1337_per_tree_jumps_candidate_control_20261029']=plan['continuation_preparation']['per_tree_jumps_control']
    if '0010_source_bound_parser_retry' in plan['continuation_preparation']:
        ledger['teacher1337_new0010_source_bound_parser_retry_20261029']=plan['continuation_preparation']['0010_source_bound_parser_retry']
    if 'F_fixed_case_support' in plan['continuation_preparation']:
        ledger['fixed0002_event3_independent_finite_support_and_emission_scope_20261029']={
            'at':now.isoformat(), 'evidence':plan['local_finite_support_evidence'],
            'four_node_legal_classes':10, 'off_event2_classes':7, 'off_next_boundary_classes':1,
            'current_output_prediction_bytes_equal':True, 'physical_quality_gain_proven':False,
            'new_qualified_sequences':0, 'full_F_or_A_K_accepted':False}
    if 'teacher3407_structure_control' in plan['continuation_preparation']:
        value=plan['continuation_preparation']['teacher3407_structure_control']
        ledger['teacher3407_local_structural_parser_failure_and_workload_evidence_20261029']=value
    if 'V2V_pose_source_contract_audit' in plan['continuation_preparation']:
        ledger['V2V_pose_source_contract_and_preserved_diagnostic_join_20261029']=plan['continuation_preparation']['V2V_pose_source_contract_audit']
    if 'stage1_all13_tracking_figure' in plan['continuation_preparation']:
        ledger['stage1_all13_tracking_figure_source_and_visual_QA_20261029']=plan['continuation_preparation']['stage1_all13_tracking_figure']
    if 'priority_source_aware_transition' in plan['continuation_preparation']:
        ledger['teacher3407_priority_current_verifier_to_preserved_groups_preparation_20261029']=plan['continuation_preparation']['priority_source_aware_transition']
    if 'priority_preserved_groups_full_source_format_readback' in plan['continuation_preparation']:
        ledger['teacher3407_preserved46_training_groups_full_source_format_readback_20261029']=plan['continuation_preparation']['priority_preserved_groups_full_source_format_readback']
    if 'priority_mixed_source_consumer_interface_audit' in plan['continuation_preparation']:
        ledger['teacher3407_mixed_producer_frozen_priority_consumer_interface_audit_20261029']=plan['continuation_preparation']['priority_mixed_source_consumer_interface_audit']
    if 'priority_actual_mixed_source_roles' in plan['continuation_preparation']:
        ledger['teacher3407_actual_mixed_source_roles_and_original48_conditions_20261029']=plan['continuation_preparation']['priority_actual_mixed_source_roles']
    if 'priority_mixed_input_evidence_boundary' in plan['continuation_preparation']:
        ledger['teacher3407_mixed_groups_and_six_scope_evidence_boundary_preparation_20261029']=plan['continuation_preparation']['priority_mixed_input_evidence_boundary']
    if 'priority_original_numerical_source_lineage' in plan['continuation_preparation']:
        ledger['teacher3407_original_to_compact_numerical_source_lineage_20261029']=plan['continuation_preparation']['priority_original_numerical_source_lineage']
    if 'priority_portable_preserved_evidence_reader' in plan['continuation_preparation']:
        ledger['teacher3407_portable_preserved_evidence_reader_preparation_20261029']=plan['continuation_preparation']['priority_portable_preserved_evidence_reader']
    if 'teacher3407_original_five_scope_supplement' in plan['continuation_preparation']:
        ledger['teacher3407_original_five_scope_supplement_required_20261029']=plan['continuation_preparation']['teacher3407_original_five_scope_supplement']
        ledger['current_teacher3407_qualification_scope_20261029']=plan['coverage']['teacher3407']
    if 'teacher3407_five_scope_schema_SQL_compatibility' in plan['continuation_preparation']:
        ledger['teacher3407_five_scope_schema_SQL_compatibility_preparation_20261029']=plan['continuation_preparation']['teacher3407_five_scope_schema_SQL_compatibility']
    if 'teacher3407_original_cache_constructor_binding' in plan['continuation_preparation']:
        ledger['teacher3407_original_cache_constructor_only_binding_20261029']=plan['continuation_preparation']['teacher3407_original_cache_constructor_binding']
    if 'teacher3407_original_six_scope_source_join' in plan['continuation_preparation']:
        ledger['teacher3407_original_six_scope_same_database_join_preparation_20261029']=plan['continuation_preparation']['teacher3407_original_six_scope_source_join']
    ledger['current_goal_turn_classification']=dict(
        reconciled_at=now.isoformat(), evidence_record=plan.get('current_bounded_step_record'),
        **plan['current_bounded_step'])
    live = json.loads(Path(plan['live_evidence']['path']).read_bytes())
    live0010 = plan['runtime_summary']['0010']
    progress = live0010['latest_progress']
    teacher = live['tasks']['teacher3407']
    if 'teacher3407_original_five_scope_actual_progress' in plan['continuation_preparation']:
        ledger['teacher3407_original_five_scope_actual_progress_20261029']=plan['continuation_preparation']['teacher3407_original_five_scope_actual_progress']
        ledger['teacher3407_current_scoped_numeric_coverage_20261029']=plan['coverage']['teacher3407']
    ledger['latest_publication_plan_runtime_observation'] = {
        'at':continuation['at'] if continuation else live['at'], '0010':live0010,
        'platform_observation_at':live['at'],
        'teacher3407':{key:teacher[key] for key in ['id','status','platform_started','platform_wall_seconds','per_sequence_CPU','latest_progress_records']},
        'teacher3407_production_observation':plan['runtime_summary'].get('teacher3407_production_observation'),
        'source_transfer':plan['runtime_summary'].get('source_transfer'),
        'prefix_JSON_control':plan['runtime_summary'].get('prefix_JSON_control'),
        'per_tree_jumps_control':plan['runtime_summary'].get('per_tree_jumps_control'),
        'teacher3407_local_structure_control':plan['runtime_summary'].get('teacher3407_local_structure_control'),
        'teacher3407_local_five_scope_supplement':plan['runtime_summary'].get('teacher3407_local_five_scope_supplement'),
        'post_live_continuation':continuation,
        'new_numeric_acceptance':plan['current_bounded_step']['new_numeric_acceptance'], 'live_evidence':plan['live_evidence']}
    ledger['next_action'] = (
        'Full original A-K plan remains active and incomplete. Latest live evidence'+live['at']+': '
        '0010 wall_seconds='+str(live0010['wall_seconds'])+', latest production='+json.dumps(progress)+
        ', state='+str(live0010['state']['Status'])+', CPU_seconds='+str(live0010['CPU_seconds'])+
        ', comparable CPU delta='+str(live0010.get('CPU_delta_seconds'))+
        '/'+str(live0010.get('CPU_delta_wall_seconds'))+'wall seconds; finalCPUunknown afterterminal, earlierCPUisnotfinal. '
        '3090teacher3407 platform wall_seconds='+str(teacher['platform_wall_seconds'])+', four numeric lanes remain running; '
        'latest production records='+json.dumps(teacher['latest_progress_records'])+'. '
        'No new fully qualified teacher cohort; local missing-five progress is recorded separately below. Preserve all existing jobs. '
        'Mainforest6/46plus40 authorized retry unused. A100 worker observation: '+
        next(item['next'] for item in plan['execution_queue'] if item['id']=='mainforest2027')+'. '
        'SparseCoop native7member81920B package44softwarecontrols prepared; '
        'obsolete61440B dispatcher metadata gate corrected before any attempt, actual sealed package unchanged; '
        'specific publication approval pending, original8rank once execution unused. '
        'V2V272committed-event capacity trajectory verified read-only:935361/970694prefixes archived, '
        '74merge-events account882761prefix-growth; failed transaction not observed. '
        'Prepared source-bound single-event entry and all-registered-artifact collector: '
        '151sources,7985inputmembers,1.22GBdatabase fully read back;29entry and18observer controls passed. '
        'Exact2500054B package95a72512 publication and one diagnostic authorization pending; '
        'original Linux/CUDA admission and real failed transaction remain unexecuted. '
        'No budget changes or scientific acceptance inferred. Long-SCOPE bounded primary-asset recheck found no '
        'author-verifiable implementation/checkpoint in checked sources. '
        'M3old controlled entry6327488 and later single-BLAS entry33176a are separate attempts; '
        'old19terminal artifacts rehashed and current112original11sources all match. '
        '4files18924B reviewed staging contract plus complete collector10controls ready; '
        'specific once-only retry grant remains pending, no new M3 attempt started. Continue independent preparation, '
        'retain all failure and authorization gates; no commit/push.'
    )
    ledger['next_action'] += ' Current per-attempt execution actions: ' + json.dumps([
        {'id':item['id'],'state':item['state'],'authority':item['authority'],'next':item['next']}
        for item in plan['execution_queue'] if item['id'] in ['keep_0010','source_remaining23','M3_2027','prefix_JSON_control','per_tree_jumps_control','0010_source_bound_parser_retry','F_fixed0002_support','teacher3407_structure_control','teacher3407_five_scope_supplement','priority_linux']
    ],ensure_ascii=False)
    if plan.get('operating_plan_ref'):
        ledger['current_operating_plan'] = {
            'at': plan['at'], 'plan': plan['operating_plan_ref'],
            'readable_plan': plan['operating_plan_markdown_ref'],
            'goal_levels': plan['goal_levels'], 'dependency_stages': plan['dependency_stages'],
            'execution_queue': plan['operating_queue'], 'execution_history': plan['execution_history'],
            'goal_complete': False, 'publication_evidence_ready': False}
        ledger['latest_publication_plan_runtime_observation'].update(
            local_process_interruptions=plan['runtime_summary']['local_process_interruptions'],
            teacher3407_0087_report_control=plan['runtime_summary']['teacher3407_0087_report_control'])
        ledger['next_action'] = (
            'Follow the current operating plan and its timestamped evidence. Full A-K scope and original '
            'tolerances remain unchanged. I0 train-only configuration selection precedes G/H; '
            'I1 isolated repeated cost measurement follows configuration freezing. Historical completed '
            'controls and failed attempts are not live jobs. Missing local0056/rank7 processes have no '
            'terminal acceptance; preserve partial files and do not automatically retry. '
            'The explicitly approved local0087 paired control is tracked separately. Current queue: '
            + json.dumps(plan['operating_queue'], ensure_ascii=False))
    assert LEDGER.read_bytes() == old, 'ledger changed concurrently; preserve and reconcile before update'
    temporary = LEDGER.with_name(LEDGER.name + '.capacity-preparation-pending')
    with temporary.open('x') as stream:
        json.dump(ledger, stream, indent=2, ensure_ascii=False); stream.write('\n')
    temporary.replace(LEDGER)
    verification = dict(at=now.isoformat(), full_original_contract_packages=11, milestones=6,
                        identity_rechecks=keys + [key for key,value in plan['continuation_preparation'].items() if isinstance(value,dict) and 'path' in value],
                        plan_sha256=ref(plan_path)['sha256'], ledger_sha256=ref(LEDGER)['sha256'],
                        all_plan_identity_and_coverage_checks_passed=True, goal_complete=False,
                        new_numeric_acceptance=plan['current_bounded_step']['new_numeric_acceptance'], no_commit_or_push=True,
                        verification_process_experiment_calls=0, existing_remote_task_start_stop_restart_calls=0,
                        new_local_numerical_work=plan['current_bounded_step'].get('new_local_numerical_work', plan['current_bounded_step']['new_numeric_run_started'] and not plan['current_bounded_step'].get('new_remote_numerical_work', False)),
                        new_remote_numerical_work=plan['current_bounded_step'].get('new_remote_numerical_work', False),
                        verification_process_only_counters=True,
                        bounded_step_existing_remote_task_start_stop_restart_calls=plan['current_bounded_step'].get('existing_remote_task_start_stop_restart_calls', 0),
                        teacher_or_production_modified=False)
    (HERE/'plan-reconciliation-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification))


if __name__ == '__main__':
    main()
