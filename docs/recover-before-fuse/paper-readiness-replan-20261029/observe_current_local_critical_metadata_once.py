"""One bounded, source-bound local observation; never controls an experiment."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BATCH = HERE / 'teacher3407-remaining19-first-attempts-20261029'
OBSERVER = BATCH / 'observe_remaining19_metadata_once.py'
PROGRESS = HERE / 'priority-source-aware-transition'
SOURCE_START = HERE / 'rank7-qualified-source-handoff-20261030/first-rank2-execution/actual-child-start.json'
SOURCE = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-remaining23-rank2-source-once-20261028')
READER_SHA = '7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc'


def ref(path):
    value = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(value), sha256=hashlib.sha256(value).hexdigest())


def process(pid, required):
    assert type(pid) is int and pid > 1
    command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    matches = command.returncode == 0 and all(x in command.stdout for x in required)
    result = dict(pid=pid, command_matches=matches, live_confirmed=matches,
                  command_sha256=hashlib.sha256(command.stdout.encode()).hexdigest())
    if matches:
        # Do not retain arbitrary command arguments from a potentially reused PID.
        state = subprocess.run(['ps', '-p', str(pid), '-o', 'pid=,etime=,time=,state=,lstart='],
                               capture_output=True, text=True)
        result['CPU_and_wall_snapshot'] = state.stdout.strip()
        result['state_read_returncode'] = state.returncode
    return result


def latest_source_progress():
    for line in reversed((SOURCE / 'progress-and-SSH-stderr.log').read_text(errors='replace').splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and 'compressed_bytes' in row:
            return row
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-seconds', type=int, default=45)
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= 45:
        parser.error('one bounded observation requires 0..45 seconds')
    observed = subprocess.run([sys.executable, '-B', str(OBSERVER)], capture_output=True, text=True, timeout=60)
    assert observed.returncode == 0, 'existing read-only observer failed; preserve same attempt, do not restart'
    result = json.loads(observed.stdout)
    snapshot = Path(result['report']['path'])
    assert ref(snapshot) == result['report']
    current = json.loads(snapshot.read_bytes())
    handles = []
    for active in current['active']:
        pid = active['process']['pid']
        sid = active['sequence_id']
        required = ['run_remaining_five_scope_sequence_once.py', '--sequence ' + sid]
        handles.append(dict(scope='teacher3407_five_scopes', sequence=sid, required=required,
                            before=process(pid, required)))
    source_start = json.loads(SOURCE_START.read_bytes())
    assert source_start['entry_sha256'] == READER_SHA
    required = ['read_batch_once.py', '--rank 2']
    handles.append(dict(scope='teacher1337_rank2_original_source', required=required,
                        before=process(source_start['PID'], required)))
    source_before = latest_source_progress()
    live = [h for h in handles if h['before']['live_confirmed']]
    began = time.monotonic()
    if live and args.wait_seconds:
        fd = os.open(BATCH, os.O_RDONLY)
        queue = select.kqueue()
        try:
            queue.control([select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=select.KQ_NOTE_WRITE)],
                1, args.wait_seconds)
        finally:
            queue.close()
            os.close(fd)
    for handle in handles:
        handle['after'] = process(handle['before']['pid'], handle.pop('required'))
    now = datetime.datetime.now().astimezone()
    after = latest_source_progress()
    value = dict(at=now.isoformat(), classification='verified_wait' if live else 'no_matching_live_handle_observed',
        entry=ref(Path(__file__)), original_local_observer=ref(OBSERVER), progress_snapshot=ref(snapshot),
        handles=handles, bounded_wait_seconds=time.monotonic()-began,
        latest_actual_numerical_progress=[dict(sequence=a['sequence_id'], progress=a['latest_progress'])
                                          for a in current['active']],
        source_before=source_before, source_after=after,
        source_byte_increment=(after['compressed_bytes']-source_before['compressed_bytes'])
                              if source_before and after else None,
        completed_five_scope_sequences=current['completed_five_scope_sequences'],
        completed_sequence_receipts={a['sequence_id']:
            (BATCH / ('sequence'+a['sequence_id']) / 'complete-five-scope-readback.json').exists()
            for a in current['active']},
        rank2_complete_receipt=(SOURCE/'complete-source-readback.json').exists(),
        missing_handle_is_not_a_terminal_acceptance=True, new_experiment_or_transfer=False,
        task_stop_restart_mutations=0, new_scientific_acceptance=False, goal_complete=False)
    path = HERE / ('current-local-critical-observation-'+now.strftime('%Y%m%dT%H%M%S%f')+'.json')
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(dict(report=ref(path), classification=value['classification'],
        actual_progress=value['latest_actual_numerical_progress'],
        source_bytes=after['compressed_bytes'] if after else None,
        source_byte_increment=value['source_byte_increment'],
        complete=value['completed_sequence_receipts'], rank2_complete=value['rank2_complete_receipt']), ensure_ascii=False))


if __name__ == '__main__':
    main()
