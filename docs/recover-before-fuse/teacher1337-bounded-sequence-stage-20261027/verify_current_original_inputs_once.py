"""Read back all frozen1337 inputs locally. No model, SSH, or numeric execution."""
from pathlib import Path, PurePosixPath
import datetime, hashlib, json, os, time

B = Path('/Volumes/Data/test/recover-before-fuse')
P = Path(__file__).resolve().parent
SOURCE = P.parent / 'teacher-compact-storage-20261014/seed1337-container-input-manifest.json'
SOURCE_SHA = '0640b8f8d8fd89af6cbf65c33b6dcff75d01e37bd4a59007e64ec8e843651a44'
PIN = '5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'
OUT = B / 'teacher1337-original-rank-transport-20261027/rank6/current-original-input-readback'

def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def main():
    assert not __import__('sys').flags.optimize
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA
    # This is the exact original transfer operation, not canonical JSON substitution.
    frozen = raw + b'\n'
    assert hashlib.sha256(frozen).hexdigest() == PIN
    manifest = json.loads(frozen)
    entries = manifest['files']
    assert manifest['seed'] == 1337 and len(entries) == 32692
    assert len({r['name'] for r in entries}) == 32692
    assert sum(r['bytes'] for r in entries) == manifest['total_bytes'] == 3289972388
    assert not OUT.exists() and not any(p.is_symlink() for p in [OUT, *OUT.parents])
    OUT.mkdir()
    (OUT / 'input-manifest.json').write_bytes(frozen)
    entry_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save(OUT / 'started.json', {'PID': os.getpid(), 'entry_sha256': entry_sha,
                              'manifest_sha256': PIN, 'numeric_execution': False})
    start = time.monotonic()
    count = total = 0
    try:
        for r in entries:
            relative = PurePosixPath(r['name'])
            assert not relative.is_absolute() and '..' not in relative.parts and '\\' not in r['name']
            assert relative.parts[0] in ('artifacts', 'receipts')
            path = B / relative
            assert path.is_file() and not any(p.is_symlink() for p in [path, *path.parents]), r['name']
            before = path.stat()
            assert before.st_size == r['bytes'], r['name']
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024**2), b''):
                    digest.update(block)
            assert digest.hexdigest() == r['sha256'], r['name']
            after = path.stat()
            assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            count += 1
            total += r['bytes']
            if count % 2000 == 0:
                print(json.dumps({'phase': 'original_input_full_byte_readback', 'files': count,
                                  'bytes': total, 'wall_seconds': time.monotonic() - start}), flush=True)
        assert count == 32692 and total == 3289972388
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA
        assert hashlib.sha256((OUT / 'input-manifest.json').read_bytes()).hexdigest() == PIN
        result = {'at': datetime.datetime.now().astimezone().isoformat(), 'seed': 1337,
                  'source_root': str(B), 'manifest_sha256': PIN, 'local_source_manifest_sha256': SOURCE_SHA,
                  'entry_sha256': entry_sha,
                  'original_transfer_appends_exactly_one_LF': True, 'verified_files': count,
                  'verified_bytes': total, 'all_original_input_files_full_SHA_passed': True,
                  'wall_seconds': time.monotonic() - start, 'numeric_execution': False,
                  'runtime_or_storage_admitted': False, 'new_retry_authorized': False,
                  'full_teacher_target_acceptance': False, 'remote_task_modified': False}
        save(OUT / 'complete-readback.json', result)
        print(json.dumps(result), flush=True)
    except BaseException as error:
        save(OUT / 'failure.json', {'error_type': type(error).__name__, 'message': str(error),
             'verified_files_before_failure': count, 'verified_bytes_before_failure': total,
             'numeric_execution': False, 'automatic_retry': False, 'outputs_preserved': True})
        raise

if __name__ == '__main__':
    main()
