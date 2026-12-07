"""Unexecuted Mac byte-transport candidate; all validation runs on112.

Not an authorization, resource admission, retry, or numerical entry. The
sequence0056 pinned Linux controller helpers must be prepared and qualified
before this transport can be used. Never execute the original SHA controller
on Mac. No hashing, compilation, compression, or numeric code is used here.
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = Path(__file__).absolute().parent / 'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0056'
REMOTE = '/home/lbin/rbf-approved0056-opaque-controller-preparation-20261105'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o',
       'Compression=no', 'lbin@10.100.35.112']


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['source-readback', 'stage'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert out.is_relative_to(BASE)
    assert not any(p.is_symlink() for p in (out, *out.parents))
    manifest = json.loads((SOURCE / 'candidate-stage-manifest.json').read_bytes())
    assert manifest['sequence'] == '0056' and len(manifest['files']) == 19
    before = {}
    for row in manifest['files']:
        path = Path(row['source'])
        assert path.is_absolute() and path.is_relative_to(BASE)
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert path.is_file() and path.stat().st_size == row['bytes']
        before[str(path)] = identity(path)
    # This is an opaque, Linux-generated and Linux-validated original wire.
    # Its authorization, manifest, controller and predecessor checks belong
    # to the qualified remote helper; no such qualification is claimed here.
    header = subprocess.run(SSH + ['cat ' + REMOTE + '/stage-wire.json'],
                            capture_output=True, check=True).stdout
    out.mkdir(exist_ok=False)
    command = (REMOTE + '/validate_incoming_source_bytes_once.py'
               if args.mode == 'source-readback'
               else REMOTE + '/execute_pinned_original_REMOTE.py')
    (out / 'transport-started.json').write_text(json.dumps({
        'at': datetime.datetime.now().astimezone().isoformat(),
        'sequence': '0056', 'mode': args.mode, 'automatic_retry': False,
        'Mac_SHA_or_numeric_computation': False,
    }) + '\n')
    with (out / 'stdout.log').open('xb') as stdout, (out / 'stderr.log').open('xb') as stderr:
        process = subprocess.Popen(SSH + ['python3 -B ' + command],
                                   stdin=subprocess.PIPE, stdout=stdout, stderr=stderr)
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
        stable = all(identity(Path(name)) == value for name, value in before.items())
    result = {'at': datetime.datetime.now().astimezone().isoformat(),
              'sequence': '0056', 'mode': args.mode, 'SSH_exit_code': code,
              'error_type': error, 'source_metadata_stable': stable,
              'automatic_retry': False, 'Mac_SHA_or_numeric_computation': False}
    (out / 'transport-finished.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    assert code == 0 and error is None and stable, 'preserve; no automatic retry'


if __name__ == '__main__':
    main()
