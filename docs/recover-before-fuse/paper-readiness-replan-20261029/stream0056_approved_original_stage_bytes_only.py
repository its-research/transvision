"""Mac orchestration/opaque bytes only; every SHA and original gate is on112.

No hashing, compilation, archive processing, oracle, model or numerical work.
Uses the already qualified Linux bridge and original series attempt slot.
"""
import argparse
import datetime
import json
from pathlib import Path
import shlex
import subprocess

BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = Path(__file__).absolute().parent / 'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0056'
REMOTE = '/home/lbin/rbf-approved0056-opaque-controller-preparation-20261105'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o',
       'Compression=no', 'lbin@10.100.35.112']


def identity(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to(BASE) and not out.exists()
    assert not any(p.is_symlink() for p in (out, *out.parents))
    manifest = json.loads((SOURCE / 'candidate-stage-manifest.json').read_bytes())
    assert manifest['sequence'] == '0056' and len(manifest['files']) == 19
    before = {}
    for row in manifest['files']:
        path = Path(row['source'])
        assert path.is_absolute() and path.is_relative_to(BASE) and path.is_file()
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.stat().st_size == row['bytes']
        before[str(path)] = identity(path)
    header = subprocess.run(SSH + ['cat ' + REMOTE + '/stage-wire.json'],
                            capture_output=True, check=True).stdout
    command_raw = subprocess.run(SSH + ['cat ' + REMOTE + '/stage-command.json'],
                                 capture_output=True, check=True).stdout
    command = json.loads(command_raw)
    assert command[:4] == ['python3', '-B', REMOTE + '/bridge0056_original_controller_on112_candidate.py', 'stage']
    assert all(isinstance(value, str) and '\n' not in value and '\r' not in value for value in command)
    with (SOURCE / 'stage-local-once-request.json').open('x') as stream:
        json.dump({'at': datetime.datetime.now().astimezone().isoformat(),
                   'sequence': '0056', 'automatic_retry': False,
                   'original_series_attempt_slot': True, 'Mac_computation': False}, stream)
    out.mkdir()
    (out / 'remote-command.json').write_bytes(command_raw)
    with (out / 'stdout.log').open('xb') as stdout, (out / 'stderr.log').open('xb') as stderr:
        process = subprocess.Popen(SSH + [shlex.join(command)], stdin=subprocess.PIPE,
                                   stdout=stdout, stderr=stderr)
        error = None
        try:
            process.stdin.write(header)
            for row in manifest['files']:
                path = Path(row['source'])
                assert identity(path) == before[str(path)]
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b''):
                        process.stdin.write(block)
                assert identity(path) == before[str(path)]
            process.stdin.close()
            code = process.wait()
        except BaseException as exc:
            error = type(exc).__name__
            try:
                process.stdin.close()
            except OSError:
                pass
            code = process.wait()
    stable = all(identity(Path(name)) == original for name, original in before.items())
    result = {'at': datetime.datetime.now().astimezone().isoformat(),
              'SSH_exit_code': code, 'error_type': error,
              'source_metadata_stable': stable, 'Mac_computation': False,
              'automatic_retry': False}
    (out / 'transport-complete.json').write_text(json.dumps(result) + '\n')
    print(json.dumps(result), flush=True)
    assert code == 0 and error is None and stable, 'preserve, do not retry'


if __name__ == '__main__':
    main()
