"""Linux streaming readback of every regular member and the complete archive.

An explicitly selected small subset may be saved for an independent report
audit. Large outputs remain intact in the registered artifact and at the
producer. No numerical oracle, cleanup, network request, or task launch here.
"""
from pathlib import Path, PurePosixPath
import hashlib
import re
import sys
import tarfile


def safe_name(name):
    assert isinstance(name, str) and name and '\\' not in name
    path = PurePosixPath(name)
    assert not path.is_absolute() and '..' not in path.parts
    assert str(path) == name and name not in ('.', '..')
    return name


def pin(value):
    assert type(value['bytes']) is int and value['bytes'] >= 0
    assert re.fullmatch('[0-9a-f]{64}', value['sha256'])
    return dict(bytes=value['bytes'], sha256=value['sha256'])


class DigestReader:
    def __init__(self, source, expected, progress=None):
        self.source, self.expected, self.progress = source, expected, progress
        self.count, self.last = 0, 0
        self.digest = hashlib.sha256()

    def read(self, size):
        assert type(size) is int and size >= 0
        data = self.source.read(size)
        assert isinstance(data, bytes)
        self.count += len(data)
        assert self.count <= self.expected, 'archive exceeds registered length'
        self.digest.update(data)
        if self.progress and self.count - self.last >= 256 * 1024**2:
            self.progress(dict(bytes=self.count, total_bytes=self.expected))
            self.last = self.count
        return data


def verify(source, archive_bytes, archive_sha, members, *, keep=(), destination=None,
           progress=None):
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert type(archive_bytes) is int and archive_bytes > 0
    assert re.fullmatch('[0-9a-f]{64}', archive_sha)
    assert type(members) is dict and members and len(members) <= 100000
    expected = {safe_name(name): pin(value) for name, value in members.items()}
    keep = {safe_name(name) for name in keep}
    assert keep <= set(expected)
    assert sum(expected[name]['bytes'] for name in keep) < 64 * 1024**2
    assert all(expected[name]['bytes'] < 2 * 1024**2 for name in keep)
    if keep:
        destination = Path(destination).absolute()
        assert destination.is_dir()
        assert not any(p.is_symlink() for p in (destination, *destination.parents))
    reader = DigestReader(source, archive_bytes, progress)
    seen = {}
    with tarfile.open(fileobj=reader, mode='r|') as archive:
        for member in archive:
            name = safe_name(member.name)
            assert member.type in (tarfile.REGTYPE, tarfile.AREGTYPE), 'non-regular member'
            assert name in expected, 'unregistered member'
            assert name not in seen, 'duplicate member'
            assert member.size == expected[name]['bytes'], 'member length differs'
            saved = None
            if name in keep:
                path = destination / name
                assert not any(p.is_symlink() for p in (path, *path.parents))
                path.parent.mkdir(parents=True, exist_ok=True)
                saved = path.open('xb')
            digest, count = hashlib.sha256(), 0
            try:
                with archive.extractfile(member) as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b''):
                        count += len(block)
                        assert count <= member.size
                        digest.update(block)
                        if saved is not None:
                            saved.write(block)
            finally:
                if saved is not None:
                    saved.close()
            seen[name] = dict(bytes=count, sha256=digest.hexdigest())
            assert seen[name] == expected[name], 'member bytes or full SHA differ'
    while reader.read(4 * 1024**2):
        pass
    assert reader.count == archive_bytes and reader.digest.hexdigest() == archive_sha
    assert seen == expected, 'incomplete archive member set'
    return dict(archive_bytes=reader.count, archive_SHA256=reader.digest.hexdigest(),
                members=seen, saved_small_members=sorted(keep), exact_EOF=True,
                full_archive_and_every_member_SHA_verified_on_Linux=True,
                large_payload_saved_by_this_reader=False,
                producer_outputs_or_artifacts_modified=False,
                numerical_oracle_called=False)
