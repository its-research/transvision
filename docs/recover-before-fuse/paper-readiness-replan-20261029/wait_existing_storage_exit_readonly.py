"""Wait once for an existing source-bound local storage supervisor to exit."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess

P = Path(__file__).resolve().parent
S = P/'teacher1337-remaining17-local-storage-preparation-20261030T075419'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', required=True)
    args = ap.parse_args()
    assert len(args.sequence) == 4 and args.sequence.isdigit()
    manifest = S/'remaining17-source-bound-storage-preparation.json'
    assert sha(manifest) == 'ae8c81deac1cc867ab056281352b918fb4d60a1b476dfd20d6e00bbefa2c072b'
    row = next(r for r in json.loads(manifest.read_bytes())['entries'] if r['sequence']==args.sequence)
    entry = Path(row['entry']['path'])
    assert sha(entry) == row['entry']['sha256']
    folder = entry.parent
    launch_path = folder/'launch.json'
    launch = json.loads(launch_path.read_bytes())
    assert launch['sequence'] == args.sequence
    assert launch['entry_sha256'] == sha(entry)
    pid = launch['PID']
    command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    assert command.returncode == 0 and str(entry) in command.stdout
    before = subprocess.check_output(['ps', '-p', str(pid), '-o', 'pid=,etime=,time=,state=,lstart='], text=True).strip()
    with (folder/'one-shot-exit-wait.jsonl').open('x') as stream, contextlib.closing(select.kqueue()) as queue:
        def emit(value):
            stream.write(json.dumps(value)+'\n')
            stream.flush()
            print(json.dumps(value), flush=True)
        event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                             flags=select.KQ_EV_ADD|select.KQ_EV_ONESHOT,
                             fflags=select.KQ_NOTE_EXIT)
        queue.control([event], 0, 0)
        emit(dict(phase='existing_storage_exit_wait_begin', at=datetime.datetime.now().astimezone().isoformat(),
                  sequence=args.sequence, target_PID=pid, observer_PID=os.getpid(),
                  actual_process=before, target_command_SHA=hashlib.sha256(command.stdout.encode()).hexdigest(),
                  launch_path=str(launch_path), launch_SHA=sha(launch_path),
                  periodic_timer=False, signals_sent=0, experiment_calls=0))
        events = queue.control(None, 1, None)
        assert len(events)==1 and events[0].ident==pid and events[0].fflags & select.KQ_NOTE_EXIT
        emit(dict(phase='existing_storage_process_exit_observed', at=datetime.datetime.now().astimezone().isoformat(),
                  sequence=args.sequence, target_PID=pid, original_collector_required=True,
                  exit_event_is_not_storage_SHA_acceptance=True, experiment_calls=0))


if __name__ == '__main__':
    main()
