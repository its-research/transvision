"""Candidate byte-preserving clone; never overwrites or hardlinks evidence.

Not integrated into frozen collectors and not a scientific admission tool.
"""
import hashlib
import os
from pathlib import Path
import shutil
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verified_clone(source, destination, expected_sha256):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError('source must be a regular non-symlink file')
    if digest(source) != expected_sha256:
        raise ValueError('source SHA mismatch')
    # Exclusive creation prevents replacing any prior result or symlink.
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    method = 'stream_copy'
    try:
        with os.fdopen(fd, 'wb') as dst, source.open('rb') as src:
            if sys.platform.startswith('linux'):
                import fcntl
                try:
                    fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # FICLONE
                    method = 'filesystem_reflink'
                except OSError as error:
                    import errno
                    if error.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EXDEV, errno.EINVAL):
                        raise
                    dst.seek(0)
                    dst.truncate(0)
            if method == 'stream_copy':
                shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        if digest(source) != expected_sha256 or digest(destination) != expected_sha256:
            raise ValueError('post-copy SHA mismatch; partial destination preserved')
        a, b = source.stat(), destination.stat()
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            raise ValueError('hardlinks are not permitted')
        return {'method': method, 'sha256': expected_sha256, 'bytes': b.st_size,
                'independent_inode': True, 'scientific_acceptance': False}
    except BaseException:
        # Preserve partial evidence; do not automatically delete failed outputs.
        raise
