"""Restore the declared original Conda prefix in a new data-disk directory.

Operator-approved single retry only; does not execute the interpreter or models.
Binary relocation follows Conda 24.7.1 core/portability.py (BSD-3-Clause),
https://github.com/conda/conda/blob/24.7.1/conda/core/portability.py.
"""
import datetime
import hashlib
import json
import pathlib
import re
import shlex
import sys
import tarfile
import traceback

ROOT = pathlib.Path('/run/media/lbin/data/recover-before-fuse/DMSTrack-warmup-memory-20261126/python37-recovery')
PACKAGE = ROOT / 'python-package-admission/python-3.7.16-h7a1cb2a_0.tar.bz2'
PACKAGE_SHA = 'e151c370b49bc7b8970ada28d3094bab8c4b0be0a8a0771e6de19f414bd258a6'
ORIGINAL_PREFIX = '/home/lbin/miniconda3/envs/py37'
ORIGINAL_BINARY_SHA = '86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f'
RAW_BINARY_SHA = 'dbe0e76486f4ca152d9ade432f8cffc636be013994346afe18e9b6e4f2aa2a80'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def relocate(raw, placeholder, mode):
    result = raw
    for encoding in ('utf-8', 'utf-16-le', 'utf-16-be', 'utf-32-le', 'utf-32-be'):
        old, new = placeholder.encode(encoding), ORIGINAL_PREFIX.encode(encoding)
        if mode == 'text':
            result = result.replace(old, new)
        elif mode == 'binary':
            zero = '\0'.encode(encoding)
            pattern = re.compile(re.escape(old) + b'(?:(?!(?:' + zero + b')).)*' + zero,
                                 flags=re.DOTALL)
            def replacement(match):
                count = match.group().count(old)
                padding = (len(old) - len(new)) * count
                if padding < 0:
                    raise ValueError('prefix exceeds declared placeholder')
                return match.group().replace(old, new) + b'\0' * padding
            result = pattern.sub(replacement, result)
        else:
            raise ValueError('undeclared relocation mode')
    if mode == 'binary' and len(result) != len(raw):
        raise ValueError('binary length changed')
    return result


def main():
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux only')
    out = ROOT / 'prefix-restoration-v2'
    out.mkdir(mode=0o700)
    receipt = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'interpreter_executed': False, 'model_executed': False,
               'automatic_retry': False, 'historical_failed_attempt_preserved': True,
               'canonical_original_prefix': ORIGINAL_PREFIX}
    (out / 'started.json').write_text(json.dumps(receipt, indent=2))
    try:
        if PACKAGE.stat().st_size != 48726514 or sha(PACKAGE) != PACKAGE_SHA:
            raise ValueError('original official package changed')
        payload = out / 'payload'
        payload.mkdir()
        with tarfile.open(PACKAGE, 'r:bz2') as archive:
            members = archive.getmembers()
            if len(members) != 2035 or sum(m.size for m in members) != 99076826:
                raise ValueError('original package member coverage changed')
            if len(set(m.name for m in members)) != len(members):
                raise ValueError('duplicate package members')
            for m in members:
                p = pathlib.PurePosixPath(m.name)
                if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
                    raise ValueError('unsafe package member')
            archive.extractall(payload, filter='data')
        if sha(payload / 'bin/python3.7') != RAW_BINARY_SHA:
            raise ValueError('uninstalled package interpreter changed')
        entries = [shlex.split(line) for line in (payload / 'info/has_prefix').read_text().splitlines()]
        if any(len(row) != 3 for row in entries) or len({row[2] for row in entries}) != len(entries):
            raise ValueError('invalid declared relocation manifest')
        changed = {}
        for placeholder, mode, relative in entries:
            name = pathlib.PurePosixPath(relative)
            if name.is_absolute() or '..' in name.parts:
                raise ValueError('unsafe relocation path')
            path = payload / relative
            if path.is_symlink() or not path.is_file():
                raise ValueError('relocation must target a package regular file')
            before = path.read_bytes()
            after = relocate(before, placeholder, mode)
            path.write_bytes(after)
            changed[relative] = {'mode': mode,
                'before_sha256': hashlib.sha256(before).hexdigest(),
                'after_sha256': sha(path), 'bytes_before': len(before), 'bytes_after': len(after)}
        binary_sha = sha(payload / 'bin/python3.7')
        if binary_sha != ORIGINAL_BINARY_SHA:
            raise ValueError('relocated original interpreter SHA mismatch')
        inventory = {}
        for path in sorted(payload.rglob('*')):
            relative = str(path.relative_to(payload))
            if path.is_symlink():
                inventory[relative] = {'symlink': str(path.readlink())}
            elif path.is_file():
                inventory[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
        (out / 'restored-package-files.json').write_text(json.dumps(inventory, indent=2))
        receipt.update(status='original_interpreter_bytes_restored', package_sha256=PACKAGE_SHA,
            python_sha256=binary_sha, original_python_SHA_exact=True, relocation=changed,
            restored_file_manifest_sha256=sha(out / 'restored-package-files.json'),
            shared_library_and_environment_admission_pending=True)
    except BaseException as error:
        receipt.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        receipt['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out / 'result.json').write_text(json.dumps(receipt, indent=2))
        (out / 'result.sha256').write_text(sha(out / 'result.json') + '\n')
        print(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'original_interpreter_bytes_restored' else 1


if __name__ == '__main__':
    raise SystemExit(main())
