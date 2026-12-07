"""Opaque Mac byte transport only; Linux performs every SHA and terminal gate.

Use only after the specific original-seven transfer grant, successful0056
terminal, and renewed112 resource admission. No payload is saved on112.
"""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = BASE / 'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-unused-own-decoded-resource-admission-20261030/sequence0056/source_preparation.json'
REMOTE = '/home/lbin/rbf-approved0056-opaque-controller-preparation-20261105'


def identity(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt-directory', type=Path, required=True)
    args = parser.parse_args()
    out = args.receipt_directory.absolute()
    assert out.is_relative_to(BASE) and not any(p.is_symlink() for p in (out, *out.parents))
    files = json.loads(SOURCE.read_text())['original_files']
    before = {}
    for row in files:
        path = Path(row['path'])
        assert path.is_relative_to(BASE) and path.is_file()
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.stat().st_size == row['bytes']
        before[str(path)] = identity(path)
    out.mkdir(exist_ok=False)
    with (out / 'remote.stdout').open('xb') as stdout, (out / 'remote.stderr').open('xb') as stderr:
        process = subprocess.Popen(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
             '-o', 'Compression=no', 'lbin@10.100.35.112',
             'python3 -B ' + REMOTE + '/verify0056_original7_stream_once.py --authorization '
             + REMOTE + '/actual-human-original7-stream-grant.json'],
            stdin=subprocess.PIPE, stdout=stdout, stderr=stderr)
        try:
            for row in files:
                path = Path(row['path'])
                assert identity(path) == before[str(path)]
                with path.open('rb') as stream:
                    shutil.copyfileobj(stream, process.stdin, 4 * 1024**2)
                assert identity(path) == before[str(path)], 'source changed during transport'
            process.stdin.close()
            code = process.wait()
        except BaseException:
            process.stdin.close()
            process.wait()
            raise
    assert code == 0, 'preserve the same failed attempt; no automatic retry'
    for row in files:
        assert identity(Path(row['path'])) == before[row['path']]
    (out / 'transport-complete.json').write_text(json.dumps({
        'SSH_exit_code': code, 'Mac_computation': False,
        'source_metadata_stable': True, 'automatic_retry': False}) + '\n')


if __name__ == '__main__':
    main()
