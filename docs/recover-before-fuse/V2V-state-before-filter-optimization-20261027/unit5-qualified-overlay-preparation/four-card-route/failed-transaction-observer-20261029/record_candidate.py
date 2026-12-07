"""Seal local preparation evidence; never launch a diagnostic or experiment."""
from pathlib import Path
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent


def ref(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    control = json.loads((HERE / 'software-controls.json').read_bytes())
    trace = json.loads((HERE / 'committed-capacity-trajectory.json').read_bytes())
    assert control['checks'] == 18 and control['passed']
    assert control['candidate_sha256'] == ref(HERE / 'capacity_observer.py')['sha256']
    assert trace['committed_events'] == 272 and trace['last_committed']['prefixes'] == 970694
    report = dict(
        at=datetime.datetime.now().astimezone().isoformat(),
        scope='Prepared observer and committed-audit analysis; not a submitted or authorized failed-event retry',
        files={name: ref(HERE / name) for name in (
            'capacity_observer.py', 'test_capacity_observer.py', 'software-controls.json',
            'audit_committed_capacity.py', 'committed-capacity-trajectory.json',
            'software-control-preparation-failure.json')},
        sources=control['frozen_sources'],
        verified_software_controls=18,
        committed_capacity_evidence=dict(
            committed_events=272, merge_events=trace['merge_event_count'],
            prefix_growth_in_merge_events=trace['total_prefix_growth_in_merge_events'],
            total_prefixes=970694, archived_prefixes=935361, live_prefixes=35333,
            prefix_limit=1000000, remaining_prefix_capacity=29306,
            archived_fraction=trace['final_archived_fraction']),
        observer_records=['event identity', 'partition changes and predecessor IDs',
                          'per-component prefix and member counts',
                          'complete/unknown live-frontier counts',
                          'original storage guard return or exception before rollback',
                          'CPU and wall timestamps', 'observation failures'],
        control_limits=['Synthetic guard tests do not prove real-event instrumentation equivalence.',
                        'Production audit fields are existing evidence, not independent numeric recomputation.',
                        'The actual failed event and its in-memory counts have not been rerun or observed.',
                        'Storage compression and unique-digest counting cannot be treated as an increase of the frozen logical budget.'],
        next_preparation=['Bind exact original event272, committed DB, 151 runtime sources, model/cache/schedule and original Linux/CUDA environment.',
                          'Prepare new-copy single-transaction runner, artifact collector and one-attempt contract.',
                          'Obtain applicable explicit failed-diagnostic/publication authorization only after the concrete entry is reviewable.',
                          'If the frozen logical budget is legitimately exhausted, preserve an infeasible result; do not enlarge caps or silently reclassify it as accepted.'],
        execution_entry_ready=False, specific_failed_diagnostic_authorized=False,
        actual_failed_event_replayed=False, numerical_acceptance=False,
        source_or_original_database_modified=False, live_task_modified=False,
        automatic_retry=False, goal_complete=False)
    with (HERE / 'candidate-readiness.json').open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(ref(HERE/'candidate-readiness.json')))


if __name__ == '__main__':
    main()
