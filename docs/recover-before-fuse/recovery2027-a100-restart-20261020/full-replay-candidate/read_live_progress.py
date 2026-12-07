"""Read current full replay progress; never mutate ClearML tasks."""
import datetime
import json
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session

TASK_ID = '03225babc6c34e45b56f202190ddfcb0'

def main():
    task = Task.get_task(task_id=TASK_ID)
    response = Session().send_request('events', 'get_task_log', json={
        'task': TASK_ID, 'batch_size': 500, 'order': 'desc'})
    response.raise_for_status()
    latest = {}
    sequences = []
    for event in response.json()['data']['events']:
        for line in event.get('msg', '').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get('kind') == 'rbf_experiment_progress_v1' and row.get('stage') == 'paper_replay_events':
                context = row.get('context', {})
                key = context.get('output_directory')
                if not key:
                    continue
                item = {k: row.get(k) for k in ('completed', 'total', 'elapsed_seconds', 'eta_seconds', 'eta_scope')}
                item.update(sequence_ids=context.get('sequence_ids'), output_directory=key,
                            timestamp=event.get('timestamp'))
                previous = latest.get(key)
                if previous is None or (item['timestamp'], item['completed']) > (previous['timestamp'], previous['completed']):
                    latest[key] = item
            elif row.get('phase') == 'coupled_forest_sequence_progress':
                sequences.append({**row, 'log_timestamp': event.get('timestamp')})
    journal_path = Path(__file__).with_name('observed-sequence-completions.json')
    journal = {'task_id': TASK_ID, 'sequences': {}, 'independent_acceptance': False,
               'scope': 'persisted observed sequence-completion logs; not full coverage or acceptance'}
    if journal_path.exists():
        journal = json.loads(journal_path.read_text())
        assert journal['task_id'] == TASK_ID
    journal['committed_events_scope'] = (
        'rank cumulative events at sequence completion; do not sum these values across sequences'
    )
    timings = journal.setdefault('observed_completed_schedule_timings', {})
    for key, row in latest.items():
        if row.get('completed') != row.get('total') or not row.get('total'):
            continue
        previous = timings.get(key)
        if previous is None or row['timestamp'] > previous['timestamp']:
            timings[key] = row
    journal['timing_scope'] = (
        'reported schedule wall time only; not individual event CPU time, '
        'isolated resource measurement, or independent acceptance'
    )
    for row in sequences:
        if row.get('sequence_completed') is not True:
            continue
        key = str(row['sequence_id'])
        previous = journal['sequences'].get(key)
        if previous:
            assert (previous['rank'], previous['committed_events']) == (
                row['rank'], row['committed_events']), 'conflicting sequence completion'
        else:
            journal['sequences'][key] = row
    journal['checked_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    temporary = journal_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(journal, indent=2) + '\n')
    temporary.replace(journal_path)
    rank_reports = {}
    for row in sequences:
        rank = row.get('rank')
        if rank not in range(4) or row.get('sequence_completed') is not True:
            continue
        previous = rank_reports.get(rank)
        if previous is None or row['log_timestamp'] > previous['log_timestamp']:
            rank_reports[rank] = row
    rank_completed = (sum(row['completed_sequences'] for row in rank_reports.values())
                      if set(rank_reports) == set(range(4)) else None)
    result = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'task_id': TASK_ID, 'status': str(task.status),
              'recent_schedule_progress': list(latest.values()),
              'recent_sequence_reports': sequences,
              'sequence_report_committed_events_scope': journal['committed_events_scope'],
              'persisted_observed_completed_sequences': sorted(journal['sequences']),
              'latest_rank_completion_reports': rank_reports,
              'reported_completed_sequence_count': rank_completed,
              'reported_completion_scope': 'producer rank counters; missing individual completion logs require terminal archive reconciliation; not independent acceptance',
              'log_window_may_omit_older_schedules': True,
              'whole_experiment_completed_count': None,
              'artifacts': list(task.artifacts), 'independent_acceptance': False}
    Path(__file__).with_name('latest-live-progress.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
