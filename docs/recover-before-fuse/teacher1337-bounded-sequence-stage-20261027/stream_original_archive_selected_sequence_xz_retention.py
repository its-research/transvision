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
import lzma
from strict_single_xz_range_reader import StrictSingleXZReader
import shutil
import tarfile
import time
import urllib.parse
import urllib.request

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



class XZRetentionWriter:
    """Keep original bytes in one CRC64 XZ6 frame; never stage a decoded file."""
    def __init__(self, path, reserve_bytes):
        self.path = path
        self.reserve = reserve_bytes
        self.encoder = lzma.LZMACompressor(format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6)
        self.output = path.open('xb')
        self.closed = False

    def emit(self, raw):
        if raw:
            assert shutil.disk_usage(self.path.parent).free > self.reserve + len(raw)
            self.output.write(raw)

    def write(self, raw):
        assert not self.closed
        self.emit(self.encoder.compress(raw))

    def close(self):
        if not self.closed:
            try:
                self.emit(self.encoder.flush())
            finally:
                self.closed = True
                self.output.close()


def verify_retained(path, expected_bytes, expected_SHA):
    h = hashlib.sha256()
    with path.open('rb') as source:
        reader = StrictSingleXZReader(source, expected_bytes)
        for block in iter(lambda: reader.read(BLOCK), b''):
            h.update(block)
        proof = reader.complete_encoding_proof()
    assert h.hexdigest() == expected_SHA, 'retained decoded bytes differ from original member'
    assert path.stat().st_size == proof['encoded_bytes']
    assert digest(path) == proof['encoded_sha256']
    return proof


def stream_members(stream, inventory, sequence, output, reserve_bytes, progress=None):
    """No requests here: usable with a real response or deterministic fixtures."""
    output = ordinary(output)
    assert output.parent.is_dir() and not output.exists()
    assert type(reserve_bytes) is int and reserve_bytes >= 0
    expected, directories, selected = inventory_contract(inventory, sequence)
    required = sum(r['bytes'] for r in selected.values())
    assert shutil.disk_usage(output.parent).free > BLOCK + reserve_bytes
    output.mkdir()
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
    save(output / 'source-stream-started.json', {
        'sequence': sequence, 'expected_archive_bytes': inventory['archive_bytes'],
        'expected_archive_sha256': inventory['archive_sha256'],
        'selected_raw_payload_bytes': required, 'reserve_bytes': reserve_bytes,
        'ready': False, 'numeric_execution': False, 'automatic_retry': False})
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
                    target = XZRetentionWriter(output / (p.name + '.xz'), reserve_bytes) if name in selected else None
                    try:
                        src = tar.extractfile(member)
                        for block in iter(lambda: src.read(BLOCK), b''):
                            count += len(block)
                            assert count <= row['bytes']
                            h.update(block)
                            if target:
                                assert shutil.disk_usage(output).free > reserve_bytes + len(block)
                                target.write(block)
                    finally:
                        if target:
                            target.close()
                    assert count == row['bytes'] and h.hexdigest() == row['sha256']
                    seen.add(name)
                    if name in selected:
                        target_path = output / (p.name + '.xz')
                        retained_proof = verify_retained(target_path, count, row['sha256'])
                        selected_records.append({'name': name, 'path': target_path.name,
                                                 'bytes': count, 'sha256': row['sha256'],
                                                 'retained_encoding': retained_proof})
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
        for row in selected_records:
            f = output / row['path']
            assert verify_retained(f, row['bytes'], row['sha256']) == row['retained_encoding']
        result = {'at': datetime.datetime.now().astimezone().isoformat(),
                  'sequence': sequence, 'complete_archive_bytes': reader.count,
                  'complete_archive_sha256': reader.h.hexdigest(),
                  'all_original_file_members_SHA_passed': len(seen),
                  'all_original_directory_members_checked': len(seen_dirs),
                  'selected_members': selected_records, 'selected_payload_bytes': required,
                  'wall_seconds': time.monotonic() - start,
                  'full_stream_bytes_per_second': reader.count / (time.monotonic() - start),
                  'source_archive_materialized': False,
                  'selected_decoded_files_materialized': False,
                  'retained_encoding': 'single_XZ6_CRC64',
                  'retained_encoded_bytes': sum(r['retained_encoding']['encoded_bytes'] for r in selected_records),
                  'credential_values_persisted': False,
                  'registered_artifact_after_stream_recheck_required': True,
                  'external_selected_bytes_readback_required': True,
                  'numeric_use_admitted': False, 'numeric_execution': False,
                  'source_deleted': False, 'automatic_retry': False}
        save(output / 'stream-verified-pending-registered-recheck.json', result)
        return result
    except BaseException as error:
        save(output / 'source-stream-failure.json', {
            'error_type': type(error).__name__, 'compressed_bytes_read': reader.count,
            'ready': False, 'numeric_execution': False, 'automatic_retry': False,
            'all_partial_outputs_preserved': True})
        raise


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_original_http_archive(url, headers_in_memory, inventory, sequence,
                               output, reserve_bytes, progress=None):
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
    assert not u.username and not u.password and not u.query and not u.fragment
    assert reserve_bytes >= 8 * 1024**3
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
        return stream_members(response, inventory, sequence, output, reserve_bytes, progress)
