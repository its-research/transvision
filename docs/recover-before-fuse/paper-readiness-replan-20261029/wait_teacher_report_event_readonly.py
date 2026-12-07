"""Bounded foreground ClearML status wait; no scheduler or experiment computation.

Query once before and once after a bounded wait. Observer pulses are not task
progress. No model/data artifact download, SHA, task mutation, or automatic retry.
"""
from pathlib import Path
import argparse
import datetime
import json
import time
from clearml import Task

TASK_ID = '18abed2123c14d63ac411ec7ea6ba611'
TERMINAL = {'completed', 'failed', 'stopped', 'closed', 'published'}
LOG = Path(__file__).absolute().parent / 'owned-remote-wait-current.jsonl'


def record(value):
    with LOG.open('a') as stream:
        stream.write(json.dumps(value) + '\n')
    print(json.dumps(value), flush=True)


def snapshot(task, console=False):
    task.reload()
    keys = set(task.artifacts)
    sequences = {key.removeprefix('independent-targets-') for key in keys
                 if key.startswith('independent-targets-')}
    complete = sorted(sequence for sequence in sequences if all(
        prefix + sequence in keys for prefix in
        ['execution-', 'independent-targets-', 'log-', 'process-']))
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
                  task_id=TASK_ID, status=str(task.status),
                  platform_started_UTC=str(task.data.started),
                  last_update_UTC=str(task.data.last_update),
                  registered_complete_quartets=complete,
                  scientific_acceptance=False, Mac_numeric_or_SHA_work=False)
    if console:
        progress = {}
        for block in task.get_reported_console_output(number_of_reports=12):
            for line in block.splitlines():
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if row.get('phase') != 'sequence_internal_progress':
                    continue
                p = (row.get('child_record') or {}).get('progress')
                if p:
                    progress[row['sequence']] = dict(
                        phase=p.get('current_phase'), label_counts=p.get('label_counts'),
                        reported_child_wall_seconds=p.get('wall_seconds'),
                        reported_child_CPU_seconds=p.get('CPU_seconds'),
                        tree_verifications_completed=p.get('tree_verifications_completed'),
                        CPU_sample_is_existing_log_telemetry=True,
                        observed_epoch=row.get('observed_epoch'))
        result['latest_reported_internal_progress'] = progress
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-seconds', type=int, default=240)
    parser.add_argument('--baseline-sequences', required=True)
    args = parser.parse_args()
    assert 0 <= args.wait_seconds <= 300
    baseline = set(args.baseline_sequences.split(','))
    assert all(len(s) == 4 and s.isdecimal() for s in baseline)
    try:
        task = Task.get_task(task_id=TASK_ID)
        first = snapshot(task)
        record(dict(kind='bounded_readonly_observer_start', baseline=sorted(baseline),
                    no_future_checks_scheduled=True, observation=first))
        new = set(first['registered_complete_quartets']) - baseline
        if first['status'] in TERMINAL or new:
            record(dict(kind='bounded_readonly_observer_event', new_quartets=sorted(new),
                        observation=snapshot(task, console=True)))
            return
        deadline = time.monotonic() + args.wait_seconds
        while time.monotonic() < deadline:
            time.sleep(min(45, max(0, deadline - time.monotonic())))
            print(json.dumps(dict(kind='observer_waiting_not_experiment_progress',
                                  task_id=TASK_ID, no_platform_query_in_this_pulse=True)), flush=True)
        last = snapshot(task, console=True)
        record(dict(kind='bounded_readonly_observer_finished',
                    new_quartets=sorted(set(last['registered_complete_quartets']) - baseline),
                    terminal_platform_status=last['status'] in TERMINAL,
                    no_future_checks_scheduled=True, observation=last))
    except Exception as exc:
        record(dict(kind='bounded_readonly_observation_failed', error_type=type(exc).__name__,
                    original_task_terminal_not_inferred=True,
                    no_experiment_restart_or_retry=True, no_future_checks_scheduled=True))
        raise


if __name__ == '__main__':
    main()
