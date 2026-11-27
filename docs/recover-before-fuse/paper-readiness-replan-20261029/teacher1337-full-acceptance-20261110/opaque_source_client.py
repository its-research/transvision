"""Mac byte transport only: metadata, ordered file copying, real SSH exit evidence.

There is intentionally no hashlib, model import, SQLite read or numerical work.
The Linux receiver performs every content/SHA/source-qualification check.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

HOST = 'lbin@10.100.35.112'
OLD_REPO = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision')
NEW_REPO = Path('/Volumes/Data/transvision')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def physical(logical):
    path = Path(logical)
    if path.is_relative_to(OLD_REPO):
        path = NEW_REPO / path.relative_to(OLD_REPO)
    assert path.is_absolute() and '..' not in path.parts
    assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse') or path.is_relative_to(NEW_REPO)
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    return path


def identity(row):
    path = physical(row['path'])
    stat = path.stat()
    assert stat.st_size == row['bytes']
    return dict(logical_path=row['path'], physical_path=str(path), name=path.name,
                device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    assert plan['host'] == HOST and plan['sequence'] in ('0010', '0008')
    assert plan['Mac_SHA_or_numeric_computation'] is False
    files = plan['files']
    assert len(files) == 7 and len({row['path'] for row in files}) == 7
    assert [Path(row['path']).name for row in files] == [
        'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
        'resources.json', 'sequence-0.sqlite', 'timings.json']
    # No shell command construction from data. Only reviewed absolute receiver
    # paths and SHA strings are passed through the argument vector.
    command = plan['remote_argv']
    assert len(command) == 5 and command[0] == 'python3'
    assert command[1] == '/home/lbin/rbf-teacher1337-full-acceptance-20261110/verify_original7_once.py'
    assert command[2] == '/home/lbin/rbf-teacher1337-full-acceptance-20261110/source7-plan-' + plan['sequence'] + '.json'
    assert all(ch in '0123456789abcdef' for ch in command[3]) and len(command[3]) == 64
    assert command[4] == '/home/lbin/rbf-teacher1337-full-acceptance-20261110/source7-' + plan['sequence'] + '-once'
    before = [identity(row) for row in files]
    output = args.output.absolute()
    assert output.is_relative_to(NEW_REPO / 'docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-full-acceptance-20261110')
    assert not any(p.is_symlink() for p in (output, *output.parents))
    output.mkdir(exist_ok=False)
    write(output / 'actual-start.json', dict(at=now(), sequence=plan['sequence'],
          source_before_metadata=before, plan=plan, Mac_SHA_or_numeric_computation=False))
    process = None
    send_error = None
    metadata_error = None
    after = None
    with (output / 'receiver.stdout.log').open('xb') as stdout, (output / 'receiver.stderr.log').open('xb') as stderr:
        try:
            process = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
                                        HOST, *command], stdin=subprocess.PIPE,
                                       stdout=stdout, stderr=stderr, close_fds=True)
            write(output / 'actual-client-process.json', dict(pid=process.pid, at=now(),
                  original_attempt_output=str(output), automatic_retry=False))
            try:
                for row, old in zip(files, before):
                    assert identity(row) == old
                    with physical(row['path']).open('rb') as source:
                        shutil.copyfileobj(source, process.stdin, length=1024**2)
                    assert identity(row) == old
            except BaseException as exc:
                send_error = dict(error_type=type(exc).__name__, error=str(exc))
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError as exc:
                    if send_error is None:
                        send_error = dict(error_type=type(exc).__name__, error=str(exc))
            result = process.wait()
            try:
                after = [identity(row) for row in files]
            except BaseException as exc:
                metadata_error = dict(error_type=type(exc).__name__, error=str(exc))
            terminal = dict(at=now(), sequence=plan['sequence'], actual_client_exit_code=result,
                            source_before_metadata=before, source_after_metadata=after,
                            source_metadata_stable=before == after,
                            send_error=send_error, metadata_error=metadata_error,
                            Mac_SHA_or_numeric_computation=False, automatic_retry=False)
            write(output / 'actual-client-terminal.json', terminal)
            assert result == 0 and send_error is None and metadata_error is None and before == after
        except BaseException as exc:
            write(output / 'failure.json', dict(at=now(), error_type=type(exc).__name__,
                  error=str(exc), actual_client_returncode=None if process is None else process.returncode,
                  automatic_retry=False, source_preserved=True))
            raise
    print(json.dumps(terminal))


if __name__ == '__main__':
    main()
