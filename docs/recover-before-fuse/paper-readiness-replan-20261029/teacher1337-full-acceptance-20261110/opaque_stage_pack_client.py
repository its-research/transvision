"""Mac transport only: copy original bytes, record metadata and actual SSH exit."""
from pathlib import Path
import argparse
import datetime
import json
import shutil
import subprocess

LOCAL = Path('/Volumes/Data/transvision')
OLD = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision')
REMOTE = '/home/lbin/rbf-teacher1337-full-acceptance-20261110'
ALLOWED = {'0041', '0093', '0062', '0005', '0004', '0082', '0068'}


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def identity(row):
    path = Path(row['source'])
    if path.is_relative_to(OLD):
        path = LOCAL / path.relative_to(OLD)
    assert path.is_relative_to(LOCAL) or path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    stat = path.stat()
    assert stat.st_size == row['bytes']
    return {'logical_path': row['source'], 'physical_path': str(path), 'name': row['name'],
        'bytes': stat.st_size, 'device': stat.st_dev, 'inode': stat.st_ino,
        'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--sequence', choices=sorted(ALLOWED), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    assert manifest['sequence'] == args.sequence and manifest['seed'] == 1337
    rows = manifest['files']
    assert len(rows) in (19, 23) and len({row['name'] for row in rows}) == len(rows)
    before = [identity(row) for row in rows]
    output = args.output.absolute()
    assert output.is_relative_to(LOCAL / 'docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-full-acceptance-20261110')
    assert not any(p.is_symlink() for p in (output, *output.parents))
    output.mkdir(exist_ok=False)
    remote_output = '/dev/shm/rbf1337-future-stage-packages-20261110/sequence' + args.sequence + '-once'
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', 'lbin@10.100.35.112',
        'python3', '-B', REMOTE + '/future-stage-pack-preparation/pack_' + args.sequence + '_once.py', remote_output]
    save(output / 'actual-start.json', {'at': datetime.datetime.now().astimezone().isoformat(),
        'sequence': args.sequence, 'source_before_metadata': before, 'remote_output': remote_output,
        'command': command, 'Mac_SHA_or_numeric_computation': False, 'automatic_retry': False})
    with (output / 'stdout.log').open('xb') as stdout, (output / 'stderr.log').open('xb') as stderr:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, close_fds=True)
        save(output / 'actual-client-process.json', {'pid': process.pid, 'sequence': args.sequence})
        error = None
        try:
            for row, original in zip(rows, before):
                assert identity(row) == original
                with Path(original['physical_path']).open('rb') as source:
                    shutil.copyfileobj(source, process.stdin, length=1024**2)
                assert identity(row) == original
        except BaseException as exc:
            error = {'type': type(exc).__name__, 'message': str(exc)}
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError as exc:
                error = error or {'type': type(exc).__name__, 'message': str(exc)}
        code = process.wait()
        after = None
        try:
            after = [identity(row) for row in rows]
        except BaseException as exc:
            error = error or {'type': type(exc).__name__, 'message': str(exc)}
    terminal = {'at': datetime.datetime.now().astimezone().isoformat(), 'sequence': args.sequence,
        'actual_client_exit_code': code, 'source_before_metadata': before, 'source_after_metadata': after,
        'source_metadata_stable': before == after, 'error': error, 'automatic_retry': False,
        'Mac_SHA_or_numeric_computation': False, 'stage_package_only_not_numerical_acceptance': True}
    save(output / 'actual-client-terminal.json', terminal)
    assert code == 0 and error is None and before == after
    print(json.dumps({'sequence': args.sequence, 'actual_client_exit_code': code,
        'source_metadata_stable': True, 'terminal': str(output / 'actual-client-terminal.json')}))


if __name__ == '__main__':
    main()
