"""Hash a full original HTTP archive, retain one complete sequence, never run math.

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
from original_source_member_wire import MemberWireWriter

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


def inventory_contract(inventory, sequence):
    assert sequence.isdecimal() and len(sequence) == 4
    expected = {r['name']: r for r in inventory['files']}
    assert len(expected) == len(inventory['files']) and expected
    ranks = set()
    directories = set()
    for name, row in expected.items():
        p = PurePosixPath(name)
        assert not p.is_absolute() and '..' not in p.parts and '\\' not in name
        assert len(p.parts) == 3 and str(p) == name
        assert p.parts[0].startswith('rank-')
        assert p.parts[1].isdecimal() and len(p.parts[1]) == 4
        ranks.add(p.parts[0])
        directories.update((p.parts[0], str(p.parent)))
        assert type(row['bytes']) is int and row['bytes'] >= 0
        h = row['sha256']
        assert len(h) == 64 and all(c in '0123456789abcdef' for c in h)
    assert len(ranks) == 1
    assert sum(r['bytes'] for r in expected.values()) == inventory['unpacked_file_bytes']
    assert inventory['members'] == len(expected) + len(directories)
    prefix = next(iter(ranks)) + '/' + sequence + '/'
    selected = {k: r for k, r in expected.items() if k.startswith(prefix)}
    assert set(PurePosixPath(k).name for k in selected) == {
        'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
        'resources.json', 'sequence-0.sqlite', 'timings.json'}
    assert len(selected) == 7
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


def stream_members_to_wire(stream, inventory, sequence, wire, progress=None):
    """No requests here: usable with a real response or deterministic fixtures."""
    expected, directories, selected = inventory_contract(inventory, sequence)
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
    wire = MemberWireWriter(wire, inventory, sequence)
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
                        selected_records.append({'name': name, 'path': p.name,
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
        assert len(selected_records) == 7
        result = {'at': datetime.datetime.now().astimezone().isoformat(),
                  'sequence': sequence, 'complete_archive_bytes': reader.count,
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


def read_original_http_archive_to_wire(url, headers_in_memory, inventory, sequence,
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
        return stream_members_to_wire(response, inventory, sequence, wire, progress)
