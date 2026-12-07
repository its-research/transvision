"""Hash a full original HTTP archive, retain a canonical batch of complete sequences, never run math.

Authorization headers are supplied only in memory. This module never persists,
prints or retries a request. A stream receipt still requires the independent
registered-artifact recheck and external byte readback before numerical use.
"""
from pathlib import Path, PurePosixPath
import datetime
import gzip
import hashlib
import json
import shutil
import tarfile
import time
import urllib.parse
import urllib.request
from original_source_batch_member_wire import BatchWireWriter
import stream_original_archive_selected_sequence_wire as original

BLOCK = 1024**2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    p = Path(path).absolute()
    assert not any(x.is_symlink() for x in (p, *p.parents))
    return p


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def inventory_contract(inventory, sequences):
    assert type(sequences) in (list, tuple) and 2 <= len(sequences) <= 6
    assert all(type(sid) is str for sid in sequences)
    assert tuple(sequences) == tuple(sorted(set(sequences))), 'unique canonical sequences required'
    expected = directories = None
    selected = {}
    for sid in sequences:
        all_members, all_dirs, one = original.inventory_contract(inventory, sid)
        if expected is None:
            expected, directories = all_members, all_dirs
        else:
            assert all_members == expected and all_dirs == directories
        assert not set(selected).intersection(one)
        selected.update(one)
    assert len(selected) == 7*len(sequences)
    return expected, directories, selected


class CountingReader:
    def __init__(self, stream, size, on_read):
        self.stream = stream
        self.size = size
        self.count = 0
        self.h = hashlib.sha256()
        self.on_read = on_read

    def read(self, n=-1):
        assert 0 <= n <= 16 * BLOCK, 'bounded transport buffers required'
        b = self.stream.read(n)
        self.count += len(b)
        assert self.count <= self.size, 'extra archive bytes'
        self.h.update(b)
        self.on_read(self.count)
        return b


def stream_members_to_wire(stream, inventory, sequences, wire, progress=None):
    """No requests here: usable with a real response or deterministic fixtures."""
    expected, directories, selected = inventory_contract(inventory, sequences)
    required = sum(r['bytes'] for r in selected.values())
    start = time.monotonic()
    seen = set()
    seen_dirs = set()
    selected_records = []
    last_progress = start

    def on_read(count):
        nonlocal last_progress
        if progress and time.monotonic() - last_progress >= 30:
            progress({'phase': 'original_archive_stream', 'compressed_bytes': count,
                      'expected_archive_bytes': inventory['archive_bytes'],
                      'verified_file_members': len(seen),
                      'wall_seconds': time.monotonic() - start,
                      'numeric_use_admitted': False})
            last_progress = time.monotonic()

    reader = CountingReader(stream, inventory['archive_bytes'], on_read)
    wire = BatchWireWriter(wire, inventory, sequences)
    try:
        with gzip.GzipFile(fileobj=reader, mode='rb') as decoded:
            # Continue over tar padding: reject hidden extra/duplicate members too.
            with tarfile.open(fileobj=decoded, mode='r|', ignore_zeros=True) as tar:
                for member in tar:
                    name = member.name.rstrip('/') if member.isdir() else member.name
                    p = PurePosixPath(name)
                    assert not p.is_absolute() and '..' not in p.parts
                    assert '\\' not in name and str(p) == name
                    if member.isdir():
                        assert name in directories and name not in seen_dirs
                        seen_dirs.add(name)
                        continue
                    assert member.isfile() and name in expected and name not in seen
                    row = expected[name]
                    assert member.size == row['bytes']
                    h = hashlib.sha256()
                    count = 0
                    target = wire.start_member(name, row) if name in selected else None
                    try:
                        src = tar.extractfile(member)
                        for block in iter(lambda: src.read(BLOCK), b''):
                            count += len(block)
                            assert count <= row['bytes']
                            h.update(block)
                            if target:
                                target.write(block)
                    finally:
                        if target:
                            target.close()
                    assert count == row['bytes'] and h.hexdigest() == row['sha256']
                    seen.add(name)
                    if name in selected:
                        selected_records.append({'name': name, 'path': str(PurePosixPath(*p.parts[1:])),
                                                 'bytes': count, 'sha256': row['sha256']})
            # Validate gzip CRC/footer and any concatenated gzip data to real EOF.
            for trailing in iter(lambda: decoded.read(BLOCK), b''):
                assert not trailing.strip(b'\0'), 'non-padding data after tar iteration'
        while reader.read(BLOCK):
            pass
        assert reader.count == inventory['archive_bytes']
        assert reader.h.hexdigest() == inventory['archive_sha256']
        assert seen == set(expected) and seen_dirs == directories
        assert len(seen) + len(seen_dirs) == inventory['members']
        assert len(selected_records) == len(selected)
        result = {'at': datetime.datetime.now().astimezone().isoformat(),
                  'sequences': list(sequences), 'complete_archive_bytes': reader.count,
                  'complete_archive_sha256': reader.h.hexdigest(),
                  'all_original_file_members_SHA_passed': len(seen),
                  'all_original_directory_members_checked': len(seen_dirs),
                  'selected_members': selected_records, 'selected_payload_bytes': required,
                  'wall_seconds': time.monotonic() - start,
                  'full_stream_bytes_per_second': reader.count / (time.monotonic() - start),
                  'source_archive_materialized': False,
                  'selected_payload_materialized_on_sender': False,
                  'credential_values_persisted': False,
                  'registered_artifact_after_stream_recheck_required': True,
                  'external_selected_bytes_readback_required': True,
                  'numeric_use_admitted': False, 'numeric_execution': False,
                  'source_deleted': False, 'automatic_retry': False}
        wire.finish(result)
        return result
    except BaseException as error:
        if progress:
            progress({'error_type': type(error).__name__, 'compressed_bytes_read': reader.count,
                      'ready': False, 'numeric_execution': False, 'automatic_retry': False})
        raise


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_original_http_archive_batch_to_wire(url, headers_in_memory, inventory, sequences,
                                       wire, progress=None):
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
    assert not u.username and not u.password and not u.query and not u.fragment
    headers = dict(headers_in_memory)
    assert not any(k.lower() in ('range', 'accept-encoding') for k in headers)
    headers['Accept-Encoding'] = 'identity'
    request = urllib.request.Request(url, headers=headers, method='GET')
    # No proxy fallback or redirects carrying the authorization to another host.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=120) as response:
        assert response.status == 200 and response.geturl() == url
        assert int(response.headers['Content-Length']) == inventory['archive_bytes']
        assert response.headers.get('Content-Encoding') in (None, 'identity')
        assert response.headers.get('Content-Range') is None
        return stream_members_to_wire(response, inventory, sequences, wire, progress)
