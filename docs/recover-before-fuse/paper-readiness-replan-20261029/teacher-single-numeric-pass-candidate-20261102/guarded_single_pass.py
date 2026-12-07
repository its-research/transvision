"""UNQUALIFIED source candidate: preserve raw SQL guards and recompute each label once.

The original raw-label driver's per-label numerical call is replaced ONLY during
an explicitly labelled guard pass. The full original trajectory driver then
calls the original numerical function for every ordered, input-identical request.
No numerical result or validated tree is retrieved from a cache. A guard-pass
summary is never a numerical acceptance report or a substitute for the join.
No experiment starts on import. No live worker change is authorized here.
"""
from pathlib import Path
import hashlib
import json
import time

NUMERIC_SHA = '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
TRAJECTORY_SHA = '6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def request_sha(record, context, config):
    return hashlib.sha256(canonical([record, context, config])).hexdigest()


class OrderedRequests:
    """Only input digests and aggregate evidence; never per-label result lookup."""
    def __init__(self):
        self.requests = []
        self.position = 0
        self.phase = 'guards'
        self.result_stream = hashlib.sha256()
        self.maximum = 0.0
        self.kinds = {}
        self.witnesses = set()
        self.completed_calls = 0

    def guard(self, record, context, config, witness_loader):
        assert self.phase == 'guards'
        self.requests.append(request_sha(record, context, config))
        w = record['probe_witness']
        # These values ONLY permit the unchanged outer SQL guards to run.
        # They are checked by original numeric code in the next ordered pass.
        # The returned object must never be emitted as a real numeric result.
        return dict(max_abs_error=0.0, charged_steps=record['charged_steps'],
                    operation_kind=record['operation']['kind'],
                    signed_model_progress=0.0,
                    raw_witnesses=(w['before_sha256'], w['after_sha256']))

    def start_numeric(self):
        assert self.phase == 'guards' and self.position == 0
        self.phase = 'numeric'

    def recompute(self, original, record, context, config, witness_loader):
        assert self.phase == 'numeric' and self.position < len(self.requests)
        digest = request_sha(record, context, config)
        assert digest == self.requests[self.position], 'ordered original input mismatch'
        result = original(record, context, config, witness_loader)
        self.result_stream.update(canonical(dict(ordinal=self.position + 1,
            component=record['component'], before=record['probe_witness']['before_sha256'],
            after=record['probe_witness']['after_sha256'], result=result)))
        self.result_stream.update(b'\n')
        self.maximum = max(self.maximum, result['max_abs_error'])
        self.kinds[result['operation_kind']] = self.kinds.get(result['operation_kind'], 0) + 1
        self.witnesses.update(result['raw_witnesses'])
        self.position += 1
        self.completed_calls += 1
        return result

    def finish(self):
        assert self.phase == 'numeric' and self.position == len(self.requests)
        assert self.completed_calls == len(self.requests)
        self.phase = 'completed'
        return dict(ordered_input_requests=len(self.requests), original_numeric_calls=self.completed_calls,
                    complete_ordered_request_stream_consumed=True,
                    complete_result_stream_sha256=self.result_stream.hexdigest(),
                    max_abs_error=self.maximum, operation_kinds=dict(self.kinds),
                    unique_raw_witnesses=len(self.witnesses),
                    numeric_result_lookup_cache=False, tree_validation_lookup_cache=False)


def verify_database(numeric, trajectory, path, expected_sha256, progress=lambda _: None):
    """New protocol, not a legacy numeric-report replacement and not yet qualified."""
    assert trajectory.numeric is numeric
    assert hashlib.sha256(Path(numeric.__file__).read_bytes()).hexdigest() == NUMERIC_SHA
    assert hashlib.sha256(Path(trajectory.__file__).read_bytes()).hexdigest() == TRAJECTORY_SHA
    assert numeric.ATOL == numeric.RTOL == 1e-8
    assert numeric.sha(path) == expected_sha256
    original = numeric.verify_candidate
    audit = OrderedRequests()
    wall = time.monotonic(); cpu = time.process_time()
    try:
        numeric.verify_candidate = audit.guard
        raw_guard_return = numeric.verify_database(path, expected_sha256, progress=progress)
    finally:
        numeric.verify_candidate = original
    guard_wall = time.monotonic() - wall
    # Discard all legacy numerical-acceptance flags and the placeholder maximum.
    guard_summary = {key: raw_guard_return[key] for key in (
        'database_sha256', 'events', 'labels', 'actual_selected_operations',
        'actual_selected_charged_steps', 'operation_kinds', 'unique_raw_witnesses')}
    del raw_guard_return
    audit.start_numeric()
    def verified_once(record, context, config, witness_loader):
        return audit.recompute(original, record, context, config, witness_loader)
    try:
        numeric.verify_candidate = verified_once
        trajectory_report = trajectory.verify_database(path, expected_sha256, progress=progress)
    finally:
        numeric.verify_candidate = original
    joined = audit.finish()
    assert guard_summary['database_sha256'] == trajectory_report['database_sha256'] == expected_sha256
    assert guard_summary['events'] == trajectory_report['events']
    assert guard_summary['labels'] == trajectory_report['labels'] == joined['original_numeric_calls']
    for key in ('actual_selected_operations', 'actual_selected_charged_steps'):
        assert guard_summary[key] == trajectory_report[key]
    assert guard_summary['operation_kinds'] == joined['operation_kinds']
    assert guard_summary['unique_raw_witnesses'] == joined['unique_raw_witnesses']
    assert numeric.sha(path) == expected_sha256
    return dict(kind='unqualified_teacher_single_numeric_pass_source_candidate_v1',
        events=guard_summary['events'], labels=guard_summary['labels'],
        raw_SQL_guard_pass=guard_summary, trajectory_report=trajectory_report,
        request_and_recomputed_result_join=joined, guard_wall_seconds=guard_wall,
        wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu,
        original_semantic_ATOL_RTOL=[1e-8,1e-8], original_numeric_source_SHA256=NUMERIC_SHA,
        original_trajectory_source_SHA256=TRAJECTORY_SHA,
        guard_pass_alone_is_numerical_acceptance=False,
        full_real_cohort_qualified=False, active_task_switch_authorized=False,
        original_numeric_function_restored=numeric.verify_candidate is original)
