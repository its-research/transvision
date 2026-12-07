"""Strict read-only prerequisites for a separately authorized 0056 continuation.

Never execute an oracle or treat partial states as a resumable checkpoint.
Keep original report headers and source references unchanged.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REVIEW_SHA = '9194f1784ca4d70ebfde4fe5596ab961955f03a35585dda4035fcf6f6444e5c3'
RUNNER_SHA = 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26'
SCOPES = ('runtime_raw_cache203_context', 'structure', 'causal')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def check_ref(spec):
    path = Path(spec['path'])
    assert path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256']
    return path


def validate_values(values, context):
    assert tuple(values) == SCOPES
    selected, request = context['sequence'], context['request']
    assert selected['sequence_id'] == '0056' and selected['expected_events'] == 188
    for stage, value in values.items():
        assert value['events'] == 188
        if stage != 'causal':
            assert value['database_sha256'] == selected['database']['sha256']
            assert value['atol'] == value['rtol'] == 1e-8
    raw, structure, causal = (values[k] for k in SCOPES)
    assert raw['sequence_id'] == structure['sequence_id'] == '0056'
    assert raw['rows'] == causal['observations'] == context['expected_observations']
    assert raw['complete_original_sequence'] is True and raw['original_sequence_events'] == 188
    for key in ('all_203_features_and_world_state_values_bound_to_raw_cache',
                'all_contexts_bound_to_exact_first_arrival_history'):
        assert raw[key] is True
    for key in ('final_model_sha256', 'checkpoint_sha256', 'cache_manifest_sha256'):
        assert raw[key] == request[key]
    for key in ('strict_explicit_residual_partition_pass', 'declared_fixed_support_coverage_pass',
                'all_padded_mass_arithmetic_independently_verified'):
        assert structure[key] is True
    for key in ('raw_observation_bytes_and_scalar_columns_verified',
                'all_cumulative_raw_factor_commit_digests_verified',
                'all_admitted_information_and_arrivals_before_decision', 'no_old_factor_rescore'):
        assert causal[key] is True


def validate():
    review_path = HERE / 'completed-scope-preservation-review.json'
    assert sha(review_path) == REVIEW_SHA
    review = json.loads(review_path.read_bytes())
    assert review['sequence'] == '0056' and review['source_task'] == '832a23d19dec4ddab3aa07963e5f6b27'
    for spec in review['small_file_evidence']:
        check_ref(spec)
    # Resolve relative to the paper plan, without copying any runtime sources.
    original = HERE.parent.parent / 'priority-source-aware-transition'
    runner_path = original / 'run_remaining_five_scope_sequence_once.py'
    assert sha(runner_path) == RUNNER_SHA
    sys.path.insert(0, str(original))
    runner = importlib.import_module('run_remaining_five_scope_sequence_once')
    context = runner.prepare('0056')
    assert context['sequence']['source_task'] == review['source_task']
    database = check_ref(review['original_database_full_bytes_reread'])
    assert context['sequence']['database']['sha256'] == sha(database)
    values, report_refs = {}, {}
    for stage in SCOPES:
        item = review['completed_scope_reports'][stage]
        expected = item['original_scope_end']['progress']['report']['report']
        assert {k: item['report'][k] for k in ('path', 'bytes', 'sha256')} == expected
        report = check_ref(expected)
        values[stage] = json.loads(report.read_bytes())
        report_refs[stage] = expected
    validate_values(values, context)
    old = database.parent
    attempt = json.loads((old / 'attempt-start.json').read_bytes())
    source = json.loads((old / 'source-readback.json').read_bytes())
    assert attempt['selected_sequence'] == context['sequence']
    assert source['database']['sha256'] == context['sequence']['database']['sha256']
    for spec in attempt['sources'].values():
        check_ref(spec)
    for name in ('fresh_state.json', 'action.json', 'completion.json'):
        assert not (old / name).exists(), 'Reconcile newly appearing completed evidence before any retry'
    return context, values, report_refs, {
        'kind': 'teacher3407_0056_three_preserved_scopes_source_bound_prerequisite',
        'sequence_id': '0056', 'events': 188, 'original_report_references': report_refs,
        'original_report_headers_rewritten': False, 'database_full_SHA_read_back': True,
        'original_numerical_source_SHA_verified': True,
        'raw_cache_members_not_rehashed_by_this_helper': True,
        'missing_scopes': ['fresh_state', 'action'], 'partial_states_checkpoint_reused': False,
        'new_numerical_execution': False, 'retry_authorized': False,
        'complete_five_scopes_accepted': False, 'full46_teacher_accepted': False}


if __name__ == '__main__':
    print(json.dumps(validate()[3], ensure_ascii=False))
