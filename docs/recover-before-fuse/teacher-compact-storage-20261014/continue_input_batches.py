"""Finish finite missing-input batches, stopping on the first failed batch.

No experimental task is submitted. The unchanged receiver rechecks its shared
CPU/RAM/disk contract each time; successful batches are never sent twice.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SENDER = HERE / 'transfer_seed1337_inputs_bounded.py'
SENDER_SHA = 'cc0d632dae4d4574ab1f9b0d5877c4b4170acf1cd1a986aa9a48a421f25f5eea'
INPUT_SHA = '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'


def outcome(record, previous):
    if record.get('returncode') != 0 or 'client_error' in record:
        raise ValueError('batch failed; no retry')
    if record.get('launcher_sha256') != SENDER_SHA or record.get('manifest_sha256') != INPUT_SHA:
        raise ValueError('sender or input identity changed')
    terminal = [json.loads(x) for x in record['stdout'].splitlines() if x.strip()][-1]
    if terminal.get('status') not in ('batch_completed', 'completed'):
        raise ValueError('successful batch terminal absent')
    count = terminal['verified_files']
    if not previous < count <= 32692:
        raise ValueError('no strict verified coverage progress')
    if (terminal['manifest_sha256'] != INPUT_SHA or
            terminal['CPU_affinity'] != [1] or terminal['address_space_bytes'] != 2 * 1024**3 or
            terminal['CUDA_VISIBLE_DEVICES'] != '' or terminal['wall_limit_seconds'] != 600 or
            terminal['max_batch_bytes'] != 128 * 1024**2 or
            terminal['max_input_bytes'] != 4 * 1024**3 or
            terminal['free_reserve_bytes'] != 8 * 1024**3 or
            not 0 < terminal['received_bytes'] <= 128 * 1024**2):
        raise ValueError('batch resource contract changed')
    full = terminal.get('full_input_transfer_verified') is True
    if full != (count == 32692) or (terminal['status'] == 'completed') != full:
        raise ValueError('full input completion scope inconsistent')
    return terminal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous-receipt', type=Path, required=True)
    parser.add_argument('--previous-sha256', required=True)
    args = parser.parse_args()
    assert args.previous_receipt.resolve().parent == HERE
    raw = args.previous_receipt.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.previous_sha256
    previous_record = json.loads(raw)
    previous = outcome(previous_record, 0)['verified_files']
    assert previous < 32692
    root = HERE / 'input-successful-batch-series'
    root.mkdir(exist_ok=False)
    lock = (HERE / 'input-series.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {'status': 'running', 'pid': os.getpid(), 'previous_receipt': str(args.previous_receipt),
             'previous_sha256': args.previous_sha256, 'verified_files': previous,
             'required_files': 32692, 'completed_series_batches': 0,
             'scientific_acceptance': False, 'numeric_execution_started': False}
    def save():
        state['observed_at'] = time.time()
        temporary = root / 'state.next.json'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(root / 'state.json')
    save()
    try:
        # At least one completed file is required every iteration, and the
        # known 3.29GB source has maximum member size below 34MB. Forty batches
        # exceeds the finite byte-bound requirement without any failed retry.
        for ordinal in range(40):
            assert hashlib.sha256(SENDER.read_bytes()).hexdigest() == SENDER_SHA
            process = subprocess.Popen([sys.executable, '-u', str(SENDER)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            state.update(child_pid=process.pid, batch_ordinal=ordinal + 1)
            save()
            stdout, stderr = process.communicate()
            (root / f'batch-{ordinal + 1:02d}.stdout').write_bytes(stdout)
            (root / f'batch-{ordinal + 1:02d}.stderr').write_bytes(stderr)
            if process.returncode != 0:
                raise ValueError(f'batch child exited {process.returncode}; no retry')
            lines = [json.loads(x) for x in stdout.decode().splitlines() if x.strip()]
            result = outcome(lines[-1], previous)
            previous = result['verified_files']
            state.update(verified_files=previous, child_pid=None,
                         completed_series_batches=ordinal + 1,
                         last_batch_attempt=result['attempt'],
                         last_batch_seconds=result['wall_seconds'])
            save()
            print(json.dumps(state), flush=True)
            if result['status'] == 'completed':
                state.update(status='completed', full_input_transfer_verified=True)
                save()
                (root / 'terminal.json').write_text(json.dumps(state, indent=2))
                return
        raise ValueError('finite batch count exhausted; preserve inputs and inspect')
    except BaseException as e:
        state.update(status='stopped_on_error', error_type=type(e).__name__, error=str(e))
        save()
        (root / 'terminal.json').write_text(json.dumps(state, indent=2))
        raise


if __name__ == '__main__':
    main()
