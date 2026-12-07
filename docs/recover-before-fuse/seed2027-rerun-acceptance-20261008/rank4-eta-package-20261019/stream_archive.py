"""Candidate transport: full compressed-byte SHA, bounded safe extraction.

Caller supplies an authenticated binary stream and frozen expected size/SHA.
No network, deletion, scientific admission, or frozen collector integration.
Destination is exclusive and must remain quarantined until this returns.
"""
import hashlib
from pathlib import Path, PurePosixPath
import tarfile


class HashingReader:
    def __init__(self, source, limit):
        self.source, self.limit = source, limit
        self.count = 0
        self.sha = hashlib.sha256()

    def read(self, size=-1):
        size = min(1024 * 1024, self.limit - self.count + 1,
                   size if size >= 0 else 1024 * 1024)
        data = self.source.read(size)
        self.count += len(data)
        if self.count > self.limit:
            raise ValueError('compressed size exceeds registered size')
        self.sha.update(data)
        return data


def extract_verified(source, destination, *, expected_bytes, expected_sha256,
                     max_unpacked_bytes, max_members):
    if expected_bytes <= 0 or max_unpacked_bytes <= 0 or max_members <= 0:
        raise ValueError('positive byte and member limits required')
    if len(expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('expected lowercase SHA256 required')
    destination = Path(destination)
    destination.mkdir(parents=False, exist_ok=False)
    reader = HashingReader(source, expected_bytes)
    inventory, seen, total = [], set(), 0
    # Do not expose extracted files as accepted before the full stream is hashed.
    with tarfile.open(fileobj=reader, mode='r|gz') as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or '..' in path.parts or
                    '\\' in name or path.as_posix() in ('', '.') or
                    path.as_posix() in seen):
                raise ValueError('unsafe or duplicate archive member')
            seen.add(path.as_posix())
            if len(seen) > max_members:
                raise ValueError('member limit exceeded')
            if not (member.isdir() or member.isfile()) or member.issparse():
                raise ValueError('links, special files and sparse files are forbidden')
            total += member.size
            if member.size < 0 or total > max_unpacked_bytes:
                raise ValueError('unpacked byte limit exceeded')
            target = destination.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.isdir():
                target.mkdir(exist_ok=True)
            else:
                h = hashlib.sha256()
                remaining = member.size
                with archive.extractfile(member) as src, target.open('xb') as dst:
                    while remaining:
                        block = src.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError('truncated member')
                        dst.write(block); h.update(block); remaining -= len(block)
                inventory.append({'name': name, 'bytes': member.size, 'sha256': h.hexdigest()})
    # Tar parsers stop at end markers; hash trailing compressed bytes as well.
    while reader.read(1024 * 1024):
        pass
    if reader.count != expected_bytes or reader.sha.hexdigest() != expected_sha256:
        raise ValueError('full archive size/SHA mismatch; quarantine preserved')
    return {'archive_bytes': reader.count, 'archive_sha256': reader.sha.hexdigest(),
            'unpacked_bytes': total, 'files': inventory,
            'persistent_compressed_cache_bytes': 0, 'scientific_acceptance': False}
