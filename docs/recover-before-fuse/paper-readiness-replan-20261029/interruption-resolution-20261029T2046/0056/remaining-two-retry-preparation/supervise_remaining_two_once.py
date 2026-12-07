"""One detached supervisor for the exact separately authorized 0056 retry.

wait4 records child signals and CPU time even when Python cannot write failure.
No supervisor can guarantee a receipt after its own SIGKILL or power loss;
missing terminal evidence must remain unknown and must never trigger a retry.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import run_remaining_two_once as worker

HERE, OUTPUT, PYTHON = worker.HERE, worker.OUTPUT, worker.PYTHON


def supervise_child(command, out, release, entry):
    started, wall = worker.now(), time.monotonic()
    with (out / 'numeric.stdout-stderr.log').open('xb') as log:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        worker.write(out / 'child-start.json', dict(at=started, supervisor_PID=os.getpid(),
            child_PID=child.pid, child_entry=entry, child_command=command, release=release,
            separate_session=True, output=str(out)))
        waited, status, usage = os.wait4(child.pid, 0)
        assert waited == child.pid
        child.returncode = os.waitstatus_to_exitcode(status)
        log.flush(); os.fsync(log.fileno())
    terminal = dict(started=started, finished=worker.now(), child_PID=child.pid,
        child_entry=entry, child_command=command, release=release,
        exit_code=child.returncode, signal=(-child.returncode if child.returncode < 0 else None),
        wait_status=status, wall_seconds=time.monotonic()-wall,
        CPU_user_seconds=usage.ru_utime, CPU_system_seconds=usage.ru_stime,
        CPU_seconds=usage.ru_utime+usage.ru_stime,
        stdout_stderr=worker.ref(out / 'numeric.stdout-stderr.log'),
        automatic_retry=False, numerical_success_not_inferred_from_exit_alone=True)
    worker.write(out / 'process-exit.json', terminal)
    return terminal


def verify_start(release_sha):
    release = worker.load_release(release_sha)
    start = worker.read(worker.ref(OUTPUT / 'supervisor-start.json'))
    assert start['release'] == release and start['output'] == str(OUTPUT)
    assert start['supervisor'] == worker.ref(__file__) and start['child_entry'] == worker.ref(worker.__file__)
    worker.validate_authorization(worker.read(start['authorization']), release_sha)
    consumed = worker.read(worker.ref(HERE / 'attempt-consumed.json'))
    assert consumed['release'] == release and consumed['authorization'] == start['authorization']
    assert consumed['output'] == str(OUTPUT) and consumed['attempt_limit'] == 1
    assert Path(sys.executable).absolute() == PYTHON and sys.flags.optimize == 0
    return release


def launch(auth_path, auth_sha, release_sha):
    assert Path(sys.executable).absolute() == PYTHON and sys.flags.optimize == 0
    release = worker.load_release(release_sha)
    auth_ref = worker.ref(auth_path)
    assert auth_ref['sha256'] == auth_sha
    worker.validate_authorization(worker.read(auth_ref), release_sha)
    # Preflight is read-only and runs no numerical oracle.
    runner, context, *_ = worker.active_contract()
    resources = runner.original.resource_admission(OUTPUT, context['sequence']['database']['bytes'])
    assert not (HERE / 'attempt-consumed.json').exists()
    worker.write(HERE / 'attempt-consumed.json', dict(at=worker.now(), release=release,
        authorization=auth_ref, output=str(OUTPUT), attempt_limit=1, automatic_retry=False))
    OUTPUT.mkdir()
    worker.write(OUTPUT / 'supervisor-start.json', dict(at=worker.now(), release=release,
        authorization=auth_ref, output=str(OUTPUT), resources=resources,
        supervisor=worker.ref(__file__), child_entry=worker.ref(worker.__file__),
        new_scopes=list(worker.SCOPES), reused_scopes=list(worker.preserved.SCOPES),
        partial_checkpoint_resume=False, original_failure_cause_unresolved=True))
    command = [str(PYTHON), '-B', str(HERE / 'supervise_remaining_two_once.py'),
        '--supervise', '--release-sha256', release_sha]
    try:
        with (OUTPUT / 'supervisor.stdout-stderr.log').open('xb') as log:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        record = dict(at=worker.now(), supervisor_PID=proc.pid, command=command,
            output=str(OUTPUT), release=release, automatic_retry=False)
        worker.write(OUTPUT / 'launch.json', record)
        return record
    except BaseException as error:
        worker.write(OUTPUT / 'launch-failure.json', dict(at=worker.now(), error=repr(error),
            traceback=traceback.format_exc(), automatic_retry=False))
        raise


def supervise(release_sha):
    release = verify_start(release_sha)
    worker.write(OUTPUT / 'supervisor-running.json', dict(at=worker.now(), PID=os.getpid(),
        release=release, automatic_retry=False))
    try:
        command = [str(PYTHON), '-B', str(HERE / 'run_remaining_two_once.py'),
            '--execute', '--release-sha256', release_sha]
        terminal = supervise_child(command, OUTPUT, release, worker.ref(worker.__file__))
        worker.write(OUTPUT / 'supervisor-terminal.json', dict(at=worker.now(), PID=os.getpid(),
            release=release, child_exit_code=terminal['exit_code'],
            collection_required=terminal['exit_code'] == 0, automatic_retry=False))
        return terminal['exit_code']
    except BaseException as error:
        worker.write(OUTPUT / 'supervisor-failure.json', dict(at=worker.now(), PID=os.getpid(),
            error=repr(error), traceback=traceback.format_exc(), automatic_retry=False,
            child_may_still_be_running=True, live_observation_required=True))
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--launch', action='store_true'); mode.add_argument('--supervise', action='store_true')
    ap.add_argument('--authorization', type=Path); ap.add_argument('--authorization-sha256')
    ap.add_argument('--release-sha256', required=True); args = ap.parse_args()
    if args.launch:
        assert args.authorization and args.authorization_sha256
        print(json.dumps(launch(args.authorization, args.authorization_sha256, args.release_sha256)))
    else:
        sys.exit(supervise(args.release_sha256))
