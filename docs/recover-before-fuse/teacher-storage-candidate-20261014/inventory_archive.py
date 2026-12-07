"""Disk-free archive inventory candidate; accepts a bounded binary stream.

Run only on an admitted CPU route. Full registered SHA is mandatory; partial
results are never returned as a complete inventory. Does not delete evidence.
"""
import tarfile
import hashlib
from pathlib import PurePosixPath
from stream_archive import HashingReader


def inventory_verified(source, *, expected_bytes, expected_sha256, max_members,
                       max_unpacked_bytes):
    if min(expected_bytes, max_members, max_unpacked_bytes) <= 0:
        raise ValueError('explicit positive limits required')
    if len(expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('registered lowercase SHA256 required')
    reader = HashingReader(source, expected_bytes)
    seen, files, total = set(), [], 0
    with tarfile.open(fileobj=reader, mode='r|gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or '..' in path.parts or '\\' in member.name
                    or path.as_posix() in ('', '.') or path.as_posix() in seen):
                raise ValueError('unsafe or duplicate member')
            if not (member.isfile() or member.isdir()) or member.issparse():
                raise ValueError('unsupported member type')
            if member.size < 0 or total + member.size > max_unpacked_bytes:
                raise ValueError('unpacked byte limit exceeded')
            seen.add(path.as_posix())
            if len(seen) > max_members:
                raise ValueError('member limit exceeded')
            if member.isfile():
                # Consume every body in bounded chunks; no extraction or body retention.
                count = 0
                digest = hashlib.sha256()
                with archive.extractfile(member) as body:
                    while True:
                        block = body.read(1024 * 1024)
                        if not block: break
                        count += len(block)
                        digest.update(block)
                if count != member.size:
                    raise ValueError('truncated body')
                total += count
                files.append({'name': member.name, 'bytes': count,
                              'sha256': digest.hexdigest()})
    while reader.read(1024 * 1024): pass
    if reader.count != expected_bytes or reader.sha.hexdigest() != expected_sha256:
        raise ValueError('registered archive size/SHA mismatch')
    return {'archive_sha256': expected_sha256, 'archive_bytes':reader.count,
            'unpacked_file_bytes':total, 'members':len(seen), 'files':files,
            'max_unpacked_bytes':max_unpacked_bytes,
            'extracted_bytes':0, 'scientific_acceptance':False}
