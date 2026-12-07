"""Run the approved local control once, independently of the chat PTY.

This wrapper does not change the numerical entry, environment limits, or retry.
Its records live outside the numerical output to avoid self-referential hashes.
"""
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PLAN = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
ROOT = Path('/Volumes/Data/test/recover-before-fuse')
OUT = HERE / 'once-output'
CONTROL = HERE / 'execution'
ENTRY_SHA = 'bae672d768bdb1d0eee08deef611808c86c18a063356e8e5758e206e90481428'
CHECKER_SHA = '23d7b3792eb65c503d32f883dbc69dc50e0d463955e00c0aa43c81ed462ae30a'


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def ref(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def save(name, value):
    with (CONTROL / name).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    entry, checker = HERE/'compare_once.py', HERE/'independent_readback.py'
    assert ref(entry)['sha256'] == ENTRY_SHA
    assert ref(checker)['sha256'] == CHECKER_SHA
    approval = HERE/'direct-human-full0087-numeric-only-cache-once.json'
    grant = json.loads(approval.read_bytes())
    assert grant['approved'] and grant['output'] == str(OUT) and grant['entry_sha256'] == ENTRY_SHA
    assert not OUT.exists()
    start = time.monotonic()
    save('once-start.json', dict(at=now(), PID=os.getpid(), session_ID=os.getsid(0),
         entry=ref(entry), checker=ref(checker), approval=ref(approval), output=str(OUT),
         automatic_retry=False, resource_limits_added=False, remote_tasks_changed=False,
         source_transfer_present_field_in_frozen_entry_is_historical_constant=True,
         source_transfer_state='not_asserted_by_wrapper'))
    code = checker_code = None
    phase = 'numerical_control'
    try:
        child = subprocess.Popen([sys.executable, '-u', str(entry), '--output', str(OUT)],
                                 stdin=subprocess.DEVNULL)
        save('numeric-process-start.json', dict(at=now(), PID=child.pid, parent_PID=os.getpid()))
        code = child.wait()
        save('numeric-process-exit.json', dict(at=now(), exit_code=code, wall_seconds=time.monotonic()-start))
        if code == 0:
            phase = 'independent_SHA_and_result_readback'
            save('readback-start.json', dict(at=now(), checker=ref(checker)))
            checker_code = subprocess.run([sys.executable, '-u', str(checker), '--output', str(OUT)],
                                          stdin=subprocess.DEVNULL).returncode
    except BaseException:
        save('wrapper-failure.json', dict(at=now(), phase=phase, traceback=traceback.format_exc(),
                                         automatic_retry=False))
        raise
    finally:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        save('terminal.json', dict(at=now(), numerical_exit_code=code, readback_exit_code=checker_code,
             wall_seconds=time.monotonic()-start, child_CPU_seconds=usage.ru_utime+usage.ru_stime,
             success=code == 0 and checker_code == 0, automatic_retry=False, output_preserved=True,
             collected_report=ref(OUT/'independent-paired-readback.json')
                 if (OUT/'independent-paired-readback.json').exists() else None))


if __name__ == '__main__':
    main()
