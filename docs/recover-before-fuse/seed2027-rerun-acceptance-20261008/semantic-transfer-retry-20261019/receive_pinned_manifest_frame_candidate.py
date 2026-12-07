"""Receive a separately pinned metadata frame without consuming input payload.

The caller supplies the frozen byte length and SHA, admits resources, and owns
the stream deadline. This helper grants no deployment or retry authority.
"""
import hashlib
import os
from pathlib import Path


def receive_manifest(source, destination, *, expected_bytes, expected_sha256):
    if type(expected_bytes) is not int or expected_bytes <= 0:
        raise ValueError('positive frozen metadata size required')
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('invalid frozen metadata SHA')
    path = Path(destination).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('symlink metadata namespace forbidden')
    remaining = expected_bytes
    digest = hashlib.sha256()
    with path.open('xb') as target:
        while remaining:
            block = source.read(min(1024**2, remaining))
            if not block or len(block) > remaining:
                raise ValueError('truncated metadata frame')
            target.write(block)
            digest.update(block)
            remaining -= len(block)
        target.flush()
        os.fsync(target.fileno())
    if digest.hexdigest() != expected_sha256:
        raise ValueError('metadata SHA mismatch; preserve quarantined frame')
    # Read stored bytes independently before permitting a payload phase.
    stored = hashlib.sha256()
    count = 0
    with path.open('rb') as target:
        for block in iter(lambda: target.read(1024**2), b''):
            count += len(block)
            stored.update(block)
    if count != expected_bytes or stored.hexdigest() != expected_sha256:
        raise ValueError('stored metadata readback mismatch')
    parent_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    return {'bytes': count, 'sha256': stored.hexdigest(),
            'metadata_only': True, 'scientific_acceptance': False}
