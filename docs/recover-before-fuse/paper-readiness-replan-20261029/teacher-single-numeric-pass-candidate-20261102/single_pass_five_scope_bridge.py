"""Explicit new-target/unchanged-five cross-scope component; no legacy report synthesis.

The caller must independently bind Task, container, transport and source modules.
This component performs no numerical oracle calls and grants no teacher admission.
"""
import hashlib
import inspect
from pathlib import Path


def require_sources(original, five_report_values, cohort, protocol_reader):
    pins = [
        (original.__file__, '7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'),
        (original.original.__file__, '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377'),
        (original.remaining.__file__, 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26'),
        (inspect.getsourcefile(five_report_values), '61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871'),
        (cohort.__file__, '841db036be24bf95dcaafb7207e793eebd1e752fa47f1b54c32067a778f514e3'),
        (protocol_reader.__file__, '9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491'),
    ]
    for name, digest in pins:
        path = Path(name).absolute()
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert five_report_values.__name__ == 'five_report_values'

def join_new_target(report, record, context, reference, five_record, original,
                    five_report_values, cohort, data, manifest_sha, closure,
                    closure_sha, report_root, protocol_reader):
    selected = context['sequence']
    require_sources(original, five_report_values, cohort, protocol_reader)
    sid = selected['sequence_id']
    rows = [row for row in data['rows'] if row['sequence_id'] == sid]
    assert len(rows) == 1
    checked = cohort.validate_new(report, record, rows[0], data, manifest_sha,
                                  closure, closure_sha, report_root, protocol_reader)
    receipt, values, refs, source_protocol = five_report_values(five_record, context, original)
    # Preserve the original five-report predicates, including the admitted0056
    # lineage reader; never construct an old numeric report from SQL guards.
    original.remaining.validate(values, context)
    validate_cross_scope_fields(report, checked, values, context, reference,
                                original.original.TRAJECTORY_FLAGS)
    return dict(kind='single_pass_target_original_five_cross_scope_fields_v1',
        sequence_id=sid, database_sha256=checked['database_sha256'],
        source_task=checked['source_task'], events=checked['events'],
        labels=checked['labels'], factor_rows=checked['factor_rows'],
        five_scope_receipt=five_record['receipt'], original_five_reports=refs,
        five_evidence_source_protocol=source_protocol,
        original_five_report_predicates_called=True,
        legacy_numeric_report_synthesized=False,
        new_target_protocol_validated=True,
        task_and_terminal_transport_binding_validated=False,
        full_teacher_scientific_acceptance=False, priority_training_admitted=False,
        numerical_oracles_reexecuted=False, full_A_K_complete=False)


def validate_cross_scope_fields(report, checked, values, context, reference, trajectory_flags):
    """Field predicates only; caller must validate both source-bound protocols first."""
    selected = context['sequence']
    sid = selected['sequence_id']
    assert checked['sequence_id'] == sid
    assert checked['database_sha256'] == selected['database']['sha256']
    assert checked['source_task'] == selected['source_task']
    assert report['archive_sha256'] == selected['archive_sha256']
    assert checked['events'] == selected['expected_events']
    assert checked['labels'] == selected['expected_labels']
    assert checked['common_factor_reference'] == reference
    assert checked['factor_rows'] == context['expected_observations']
    trace = report['single_pass_targets']['protocol_report']['result']['trajectory_report']
    assert trace['observations'] == values['runtime_raw_cache203_context']['rows']
    assert trace['observations'] == values['causal']['observations']
    for flag in trajectory_flags:
        assert trace[flag] is True
    native = report['native_streams']
    assert native['all_original_streams_and_commit_chains_verified'] is True
    assert native['database_sha256'] == selected['database']['sha256']
    assert native['events'] == selected['expected_events']
    assert native['labels'] == selected['expected_labels']
    assert report['source_provenance']['exact_source_model_cache_protocol_binding'] is True
    assert report['source_provenance']['source_task'] == selected['source_task']
    assert report['priority_training_admitted'] is report['full46_teacher_accepted'] is False
    return True
