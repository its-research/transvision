"""New protocol field/stream reader; never a legacy numerical-report adapter.

The caller still must validate frozen execution/source provenance, native input,
factors and the complete cohort. This module does not rerun numerical oracles.
"""
import hashlib
import math
from pathlib import Path

NUMERIC_SHA='686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
TRAJECTORY_SHA='6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b'
METHOD_SHA='63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'
HELPER_KIND='unqualified_teacher_single_numeric_pass_source_candidate_v1'
TRAJECTORY_KIND='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2'

def integer(value,minimum=0):
    assert type(value) is int and value>=minimum
    return value

def digest(value):
    assert type(value) is str and len(value)==64
    assert all(c in '0123456789abcdef' for c in value)
    return value

def error(value):
    assert type(value) in (int,float) and math.isfinite(value) and value>=0
    return value

def validate(report,expected,requests,results):
    """Validate new-protocol evidence only, with externally source-bound counts.

    `max_abs_error` is diagnostic. No extra absolute-error ceiling is imposed:
    original per-value ATOL/RTOL checks remain in the frozen numerical function.
    Binary streams hold per-request/per-result digests, not numerical payloads;
    their integrity does not itself prove that a computation happened.
    """
    events=integer(expected['events'],1);labels=integer(expected['labels'],1)
    database=digest(expected['database_sha256'])
    assert report['phase']=='candidate'
    assert integer(report['events'],1)==events and integer(report['labels'],1)==labels
    assert report['original_floating_point_source_unchanged'] is True
    assert report['formal_same_resource_repeats'] is False
    helper=report['result']
    assert helper['kind']==HELPER_KIND
    assert integer(helper['events'],1)==events and integer(helper['labels'],1)==labels
    assert helper['original_semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert helper['original_numeric_source_SHA256']==NUMERIC_SHA
    assert helper['original_trajectory_source_SHA256']==TRAJECTORY_SHA
    for key in ('guard_pass_alone_is_numerical_acceptance','full_real_cohort_qualified','active_task_switch_authorized'):
        assert helper[key] is False
    assert helper['original_numeric_function_restored'] is True
    guard=helper['raw_SQL_guard_pass'];trace=helper['trajectory_report'];join=helper['request_and_recomputed_result_join']
    assert trace['kind']==TRAJECTORY_KIND
    for part in (guard,trace):
        assert part['database_sha256']==database
        assert integer(part['events'],1)==events and integer(part['labels'],1)==labels
    assert trace['atol']==trace['rtol']==1e-8
    for key in ('all_initial_live_states_and_archived_prefix_counts_reconstructed',
                'all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed',
                'all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed',
                'all_raw_probe_root_support_and_exclusive_mass_verified',
                'all_18_features_and_signed_targets_independently_recomputed',
                'all_probe_operations_and_charged_steps_reconstructed'):
        assert trace[key] is True
    for key in ('actual_dataset_and_full_causal_trajectory_accepted','full_real_teacher_target_admission',
                'learned_Stage2_complete','paper_performance_complete','formal_interval_certificate'):
        assert trace[key] is False
    assert integer(join['ordered_input_requests'],1)==labels
    assert integer(join['original_numeric_calls'],1)==labels
    assert join['complete_ordered_request_stream_consumed'] is True
    assert join['numeric_result_lookup_cache'] is False and join['tree_validation_lookup_cache'] is False
    assert digest(join['complete_result_stream_sha256'])==digest(report['label_result_aggregate_sha256'])
    assert error(join['max_abs_error'])==error(trace['max_abs_error'])
    kinds=guard['operation_kinds']
    assert type(kinds) is dict and kinds and all(type(k) is str and k for k in kinds)
    assert sum(integer(v) for v in kinds.values())==labels
    assert kinds==join['operation_kinds']
    for key in ('actual_selected_operations','actual_selected_charged_steps'):
        assert integer(guard[key])==integer(trace[key])
    assert integer(guard['unique_raw_witnesses'],1)==integer(join['unique_raw_witnesses'],1)
    assert type(requests) is bytes and type(results) is bytes
    assert len(requests)==len(results)==labels*32
    assert hashlib.sha256(requests).hexdigest()==digest(report['requests_SHA256'])
    assert hashlib.sha256(results).hexdigest()==digest(report['results_SHA256'])
    tree=report['tree_rewrite_proof']
    assert tree['original_method_source_sha256']==METHOD_SHA
    assert tree['reverse_transform_full_AST_equals_original'] is True
    assert tree['all_numeric_expressions_and_traversal_statements_unchanged'] is True
    assert integer(tree['original_assert_count'])==integer(tree['candidate_assert_count'])==12
    for value in (helper['wall_seconds'],helper['CPU_seconds'],report['wall_seconds'],report['CPU_seconds']):error(value)
    return dict(kind='teacher_single_pass_protocol_fields_and_stream_integrity_v1',events=events,labels=labels,
        database_sha256=database,ordered_original_numeric_calls=join['original_numeric_calls'],
        protocol_fields_and_stream_integrity_validated=True,legacy_numeric_report_emitted=False,
        numerical_oracles_reexecuted_by_reader=False,sequence_scientific_acceptance=False,
        frozen_execution_and_native_source_binding_still_required=True,factor_parity_still_required=True,
        complete_cohort_source_join_still_required=True,active_task_switch_authorized=False,
        formal_same_resource_performance_accepted=False,full_A_K_complete=False)

def validate_files(report_path,report_sha,request_path,result_path,expected):
    import json
    raw=Path(report_path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest(report_sha)
    return validate(json.loads(raw),expected,Path(request_path).read_bytes(),Path(result_path).read_bytes())
