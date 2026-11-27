"""Prepared Linux receiver: one tar, original nineteen files, no extraction.

Not executed or authorized by this file. Input is exact concatenated original
manifest file order; the existing original manifest is already on112.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile

MANIFEST = Path('/home/lbin/rbf0008-original-metadata-preparation-20261109/manifest.original.json')
MANIFEST_SHA = '3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'
TOTAL = 578150347
RESERVE = 8 * 1024**3
CONTROL = 32 * 1024**2
OUTPUT_PARENT = Path('/home/lbin/rbf0008-A100-package-preparation-20261109')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


class ExactMember:
    def __init__(self, stream, size):
        self.stream, self.remaining = stream, size
        self.digest = hashlib.sha256()

    def read(self, size):
        require(0 <= size <= self.remaining, 'member read beyond bound')
        blocks = []
        left = size
        while left:
            block = self.stream.read(left)
            require(bool(block), 'truncated input')
            blocks.append(block)
            left -= len(block)
            self.remaining -= len(block)
            self.digest.update(block)
        return b''.join(blocks)


def main(output):
    require(sys.platform == 'linux', 'Linux receiver only')
    require(not any(p.is_symlink() for p in (MANIFEST, *MANIFEST.parents)), 'symlink manifest')
    raw = MANIFEST.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'manifest SHA')
    manifest = json.loads(raw)
    files = manifest['files']
    require(manifest['sequence'] == '0008' and manifest['seed'] == 1337, 'wrong sequence')
    require(len(files) == 19 and sum(x['bytes'] for x in files) == TOTAL, 'wrong coverage')
    names = set()
    for item in files:
        name = item['name']; p = PurePosixPath(name)
        require(name and str(p) == name and not p.is_absolute() and '..' not in p.parts
                and '\\' not in name and name not in names, 'unsafe or duplicate member')
        require(type(item['bytes']) is int and item['bytes'] >= 0, 'invalid size')
        require(len(item['sha256']) == 64 and all(c in '0123456789abcdef' for c in item['sha256']), 'invalid SHA')
        names.add(name)
    require('candidate-stage-manifest.json' not in names, 'manifest name collision')
    output = Path(output).absolute()
    require(output.parent == OUTPUT_PARENT, 'wrong destination parent')
    require(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 'existing output or symlink')
    require(output.parent.is_dir(), 'prepare parent explicitly before execution')
    # Regular USTAR headers plus block padding, terminal blocks and record padding.
    members_bytes = sum(512 + ((x['bytes'] + 511) // 512) * 512 for x in files)
    members_bytes += 512 + ((len(raw) + 511) // 512) * 512
    archive_bytes = ((members_bytes + 1024 + 10239) // 10240) * 10240
    require(shutil.disk_usage(output.parent).free > archive_bytes + RESERVE + CONTROL, 'insufficient disk')
    output.mkdir()
    def save(name, value):
        with (output / name).open('x') as f:
            json.dump(value, f, indent=2); f.write('\n')
    save('attempt.json', {'started': datetime.datetime.now().astimezone().isoformat(),
                         'manifest_SHA256': MANIFEST_SHA, 'automatic_retry': False,
                         'maximum_archive_bytes': archive_bytes, 'Mac_computation': False})
    archive = output / 'sequence0008-original-payload.tar'
    verified = []
    try:
        import io
        with archive.open('xb') as saved:
            with tarfile.open(fileobj=saved, mode='w|', format=tarfile.USTAR_FORMAT) as tf:
                for item in files:
                    info = tarfile.TarInfo(item['name']); info.size = item['bytes']; info.mode = 0o444
                    reader = ExactMember(sys.stdin.buffer, item['bytes'])
                    tf.addfile(info, reader)
                    require(reader.remaining == 0 and reader.digest.hexdigest() == item['sha256'], 'input SHA mismatch: ' + item['name'])
                    verified.append({'name': item['name'], 'bytes': item['bytes'], 'SHA256': item['sha256']})
                info = tarfile.TarInfo('candidate-stage-manifest.json'); info.size = len(raw); info.mode = 0o444
                tf.addfile(info, io.BytesIO(raw))
            saved.flush(); os.fsync(saved.fileno())
        require(not sys.stdin.buffer.read(1), 'unexpected trailing input')
        require(archive.stat().st_size == archive_bytes, 'archive size mismatch')
        pins = {x['name']: (x['bytes'], x['sha256']) for x in files}
        pins['candidate-stage-manifest.json'] = (len(raw), MANIFEST_SHA)
        seen = set()
        with tarfile.open(archive, 'r:') as tf:
            for info in tf:
                require(info.type == tarfile.REGTYPE and info.name in pins and info.name not in seen, 'saved member set differs')
                size, expected = pins[info.name]; require(info.size == size, 'saved member size differs')
                h = hashlib.sha256()
                with tf.extractfile(info) as f:
                    for block in iter(lambda: f.read(4 * 1024**2), b''): h.update(block)
                require(h.hexdigest() == expected, 'saved member SHA differs')
                seen.add(info.name)
        require(seen == set(pins), 'missing saved member')
        save('complete.json', {'status': 'completed', 'verified_original_files': verified,
                              'archive_bytes': archive.stat().st_size, 'archive_SHA256': sha_file(archive),
                              'saved_members_full_SHA': len(seen), 'exact_input_EOF': True,
                              'scientific_execution': False, 'published': False, 'Mac_computation': False})
    except BaseException as e:
        save('failure.json', {'error_type': type(e).__name__, 'error': str(e),
                              'retained_partial_archive': str(archive), 'automatic_retry': False})
        raise


if __name__ == '__main__':
    require(len(sys.argv) == 2, 'one new output directory required')
    main(sys.argv[1])
