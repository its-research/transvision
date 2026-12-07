"""Disk-bounded rank transport candidate; no network or scientific admission.

The caller must supply an authenticated stream and a frozen archive identity.
This module deliberately does not launch, delete, or approve any experiment.
"""
import hashlib
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import shutil


@contextmanager
def exclusive_workspace(workspace):
    """Serialize cooperating readers; does not replace fleet/disk admission.

    Keep the lock file permanently so another process cannot lock a new inode
    while the prior reader is still holding the old one.
    """
    workspace = Path(workspace).absolute()
    if not workspace.is_dir() or any(p.is_symlink() for p in (workspace, *workspace.parents)):
        raise ValueError('existing nonsymlink workspace required')
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    fd = os.open(workspace / 'bounded-reader.lock', flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def transport(source, destination, *, archive_bytes, archive_sha256,
              max_unpacked_bytes, max_members, free_reserve_bytes,
              extractor_path, extractor_sha256):
    destination = Path(destination).absolute()
    if destination.exists() or any(p.is_symlink() for p in
                                  (destination, *destination.parents)):
        raise ValueError('exclusive nonsymlink destination required')
    if free_reserve_bytes < 0 or max_unpacked_bytes <= 0:
        raise ValueError('explicit positive storage budget required')
    # Reserve the entire allowed extraction before any writes. The caller must
    # additionally account for other admitted writers on this filesystem.
    if shutil.disk_usage(destination.parent).free < max_unpacked_bytes + free_reserve_bytes:
        raise ValueError('insufficient extraction and free reserve')
    extractor_path = Path(extractor_path)
    raw = extractor_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != extractor_sha256:
        raise ValueError('extractor source identity mismatch')
    # Compile the bytes just checked, avoiding a second unchecked source read.
    namespace = {'__name__': 'frozen_rank_transport', '__file__': str(extractor_path)}
    exec(compile(raw, str(extractor_path), 'exec'), namespace)
    proof = namespace['extract_verified'](
        source, destination, expected_bytes=archive_bytes,
        expected_sha256=archive_sha256,
        max_unpacked_bytes=max_unpacked_bytes, max_members=max_members)
    # Independently reread every stored member before declaring storage ready.
    for member in proof['files']:
        path = destination / member['name']
        digest = hashlib.sha256()
        count = 0
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                count += len(block)
                digest.update(block)
        if count != member['bytes'] or digest.hexdigest() != member['sha256']:
            raise ValueError('stored member readback mismatch')
    return dict(proof, extractor_sha256=extractor_sha256,
                stored_member_byte_readback=True,
                destination=str(destination),
                destination_device=destination.stat().st_dev,
                destination_inode=destination.stat().st_ino,
                max_unpacked_bytes=max_unpacked_bytes,
                free_reserve_bytes=free_reserve_bytes,
                scientific_acceptance=False)


def release_verified_rank(destination, storage, verification, *, expected_sequences,
                          report_path, observer=None):
    """Release only this transport's scratch after an external verifier passes.

    The caller must be the qualified verifier, not a producer's self-report.
    A durable intent and separate completion receipt preserve interrupted cleanup.
    No cloud artifact or pre-existing directory is ever removed here.
    """
    destination = Path(destination).absolute()
    report_path = Path(report_path).absolute()
    completion = report_path.with_name(report_path.name + '.released.json')
    if (destination.is_symlink() or str(destination) != storage['destination'] or
            destination.stat().st_dev != storage['destination_device'] or
            destination.stat().st_ino != storage['destination_inode']):
        raise ValueError('scratch ownership mismatch')
    if (report_path.is_relative_to(destination) or report_path.exists() or
            completion.exists() or any(p.is_symlink() for p in
                                      (report_path, *report_path.parents))):
        raise ValueError('new external receipt location required')
    if (storage.get('stored_member_byte_readback') is not True or
            verification.get('archive_sha256') != storage['archive_sha256'] or
            verification.get('bytes_events_factors_accepted') is not True):
        raise ValueError('independent rank verification required')
    sequences = verification.get('sequences', [])
    if (len(expected_sequences) != len(set(expected_sequences)) or
            len(sequences) != len(expected_sequences) or
            sorted(s['sequence_id'] for s in sequences) != sorted(expected_sequences)):
        raise ValueError('exact rank coverage required')
    members = storage['files']
    names = {m['name'] for m in members}
    if len(names) != len(members):
        raise ValueError('duplicate storage member')
    files, directories = [], []
    for path in destination.rglob('*'):
        if path.is_symlink():
            raise ValueError('scratch symlink appeared')
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            directories.append(path)
        else:
            raise ValueError('scratch special file appeared')
    if {p.relative_to(destination).as_posix() for p in files} != names:
        raise ValueError('scratch member set changed; preserve all files')
    for member in members:
        path = destination / member['name']
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if path.stat().st_size != member['bytes'] or digest.hexdigest() != member['sha256']:
            raise ValueError('scratch bytes changed; preserve all files')
    def durable_new(path, value):
        with path.open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    durable_new(report_path, {'storage': storage, 'verification': verification,
                              'release_status': 'intent_only',
                              'full_forest_accepted': False})
    receipt_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
    for path in files:
        path.unlink()
    for path in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        path.rmdir()
    destination.rmdir()
    durable_new(completion, {'release_status': 'completed',
                             'verification_receipt_sha256': receipt_sha256,
                             'archive_sha256': storage['archive_sha256'],
                             'released_bytes': sum(m['bytes'] for m in members),
                             'original_cloud_artifact_deleted': False,
                             'full_forest_accepted': False})
    return completion


def _consume_rank_unlocked(source, destination, *, archive_bytes, archive_sha256,
                 max_unpacked_bytes, max_members, free_reserve_bytes,
                 extractor_path, extractor_sha256, verifier_path, verifier_sha256,
                 rank, world, plan, checkpoint, expected, events, groups, method,
                 report_path, observer=None):
    """Candidate orchestration; caller must bind all original inputs beforehand.

    No network, scheduling or full-forest admission. Failures retain extraction.
    The rank verifier's exact source identity is bound into the durable receipt.
    """
    if not isinstance(rank, int) or not isinstance(world, int) or not 0 <= rank < world:
        raise ValueError('invalid rank/world')
    verifier_path = Path(verifier_path)
    raw = verifier_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != verifier_sha256:
        raise ValueError('rank verifier source identity mismatch')
    namespace = {'__name__': 'bound_rank_verifier', '__file__': str(verifier_path)}
    exec(compile(raw, str(verifier_path), 'exec'), namespace)
    if observer is not None:
        namespace['PROGRESS'] = observer
        original_source = source
        class ObservedReader:
            count = 0
            def read(self, size=-1):
                value = original_source.read(size)
                self.count += len(value)
                observer({'stage':'archive_read','completed':self.count,'unit':'compressed_bytes'})
                return value
        observer({'stage':'archive_read','completed':0,'unit':'compressed_bytes'})
        source = ObservedReader()
    storage = transport(source, destination, archive_bytes=archive_bytes,
                        archive_sha256=archive_sha256,
                        max_unpacked_bytes=max_unpacked_bytes, max_members=max_members,
                        free_reserve_bytes=free_reserve_bytes,
                        extractor_path=extractor_path, extractor_sha256=extractor_sha256)
    if observer is not None:
        observer({'stage':'archive_read','completed':source.count,'unit':'compressed_bytes','outcome':'completed'})
    member_names = {f['name'] for f in storage['files']}
    for sequence in sorted(groups)[rank::world]:
        prefix = f'rank-{rank}/{sequence}'
        receipt_name = prefix + '/receipt.json'
        if receipt_name not in member_names:
            raise ValueError('sequence receipt absent from verified archive')
        receipt = json.loads((Path(destination) / receipt_name).read_bytes())
        references = list(receipt['files']) + [receipt['databases'][sequence]['path']]
        for name in references:
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or '..' in path.parts or '\\' in name or
                    path.as_posix() in ('', '.') or prefix + '/' + name not in member_names):
                raise ValueError('receipt reference escapes verified sequence members')
    sequences = namespace['verify_rank'](
        destination, rank, world, plan, checkpoint, expected, events, groups, method)
    verification = {'archive_sha256': archive_sha256, 'rank': rank, 'world_size': world,
                    'plan_sha256': hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
                    'final_model_sha256': checkpoint['model_sha256'],
                    'verifier_sha256': verifier_sha256, 'sequences': sequences,
                    'bytes_events_factors_accepted': True,
                    'scope': 'candidate rank checks only; upstream identity admission required',
                    'full_forest_accepted': False}
    if observer is not None:
        observer({'stage':'verified_scratch_release','completed':0,'unit':'release_operations'})
    result = release_verified_rank(destination, storage, verification,
                                 expected_sequences=sorted(groups)[rank::world],
                                 report_path=report_path)
    if observer is not None:
        observer({'stage':'verified_scratch_release','completed':1,'unit':'release_operations','outcome':'completed'})
    return result


def consume_rank(source, destination, **kwargs):
    """Hold the shared workspace lock through extraction, verification, release."""
    with exclusive_workspace(Path(destination).absolute().parent):
        return _consume_rank_unlocked(source, destination, **kwargs)
