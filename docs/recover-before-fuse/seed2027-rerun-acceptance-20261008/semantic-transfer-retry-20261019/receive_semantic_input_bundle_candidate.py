"""Exact manifest-ordered byte stream. Caller owns resource/identity admission.

No network, implicit overwrite, cleanup, or experiment acceptance. A new
destination stays quarantined until all files and stream EOF verify.
"""
import hashlib
import os
from pathlib import Path, PurePosixPath


def entries(manifest, max_bytes):
    rows = manifest['files']
    if not rows or type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError('nonempty manifest and positive cap required')
    seen = set()
    directories = set()
    total = 0
    for row in rows:
        name, size, pin = row['bundle_relative_path'], row['bytes'], row['sha256']
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or '..' in path.parts or '\\' in name
                or path.as_posix() != name or name == '.' or name in seen):
            raise ValueError('unsafe or duplicate manifest path')
        if any(parent.as_posix() in seen for parent in path.parents):
            raise ValueError('manifest file/directory collision')
        if name in directories:
            raise ValueError('manifest file/directory collision')
        directories.update(parent.as_posix() for parent in path.parents)
        if type(size) is not int or size < 0:
            raise ValueError('invalid member size')
        if not isinstance(pin, str) or len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
            raise ValueError('invalid member SHA')
        seen.add(name)
        total += size
    if total != manifest['total_bytes'] or total > max_bytes:
        raise ValueError('manifest total or cap mismatch')
    return rows


def readback(destination, manifest, *, max_bytes):
    rows = entries(manifest, max_bytes)
    root = Path(destination).absolute()
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('symlink namespace forbidden')
    actual = set()
    for path in root.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('special file in bundle')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != {r['bundle_relative_path'] for r in rows}:
        raise ValueError('stored member set mismatch')
    proofs = []
    for row in rows:
        path = root / row['bundle_relative_path']
        digest, count = hashlib.sha256(), 0
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                count += len(block)
                if count > row['bytes']:
                    raise ValueError('stored file exceeds expected bytes')
                digest.update(block)
        if count != row['bytes'] or digest.hexdigest() != row['sha256']:
            raise ValueError('stored byte readback mismatch')
        proofs.append(dict(row))
    return {'verified_files': len(proofs), 'verified_bytes': sum(r['bytes'] for r in proofs),
            'files': proofs, 'full_byte_readback': True, 'scientific_acceptance': False}


def receive(source, destination, manifest, *, max_bytes):
    rows = entries(manifest, max_bytes)
    root = Path(destination).absolute()
    if root.exists() or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('new nonsymlink destination required')
    root.mkdir()
    for row in rows:
        path = root / row['bundle_relative_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        digest, remaining = hashlib.sha256(), row['bytes']
        with path.open('xb') as stream:
            while remaining:
                block = source.read(min(1024**2, remaining))
                if not block or len(block) > remaining:
                    raise ValueError('truncated or invalid input stream')
                stream.write(block)
                digest.update(block)
                remaining -= len(block)
            stream.flush()
            os.fsync(stream.fileno())
        if digest.hexdigest() != row['sha256']:
            raise ValueError('streamed member SHA mismatch')
    if source.read(1):
        raise ValueError('unmanifested trailing bytes')
    for directory in [p for p in root.rglob('*') if p.is_dir()] + [root]:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return readback(root, manifest, max_bytes=max_bytes)
