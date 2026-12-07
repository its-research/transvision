"""Candidate bounded batch-member wire; preserve every original byte. Not deployed."""
from pathlib import Path, PurePosixPath
import datetime
import hashlib
import json
import shutil

BLOCK = 1024**2
MAX_HEADER = 16*1024
BASE = Path('/Volumes/Data/test/recover-before-fuse')


def _write_all(stream, raw):
    view = memoryview(raw)
    while view:
        n = stream.write(view)
        assert type(n) is int and 0 < n <= len(view), 'short/failed wire write'
        view = view[n:]


def _header(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n'
    assert len(raw) <= MAX_HEADER
    return raw


class BatchWireWriter:
    def __init__(self, stream, inventory, sequences):
        self.stream = stream
        self.h = hashlib.sha256()
        self.count = 0
        self.current = None
        self.finished = False
        self.send(_header({'type': 'batch_start', 'sequences': list(sequences),
                          'archive_bytes': inventory['archive_bytes'],
                          'archive_sha256': inventory['archive_sha256']}))

    def send(self, raw):
        assert not self.finished
        _write_all(self.stream, raw)
        self.h.update(raw)
        self.count += len(raw)

    def start_member(self, name, row):
        assert self.current is None and not self.finished
        self.send(_header({'type': 'file', 'name': name, 'bytes': row['bytes'],
                           'sha256': row['sha256']}))
        self.current = {'bytes': row['bytes'], 'sha256': row['sha256'],
                        'written': 0, 'hash': hashlib.sha256()}
        return self

    def write(self, raw):
        c = self.current
        assert c is not None and len(raw) <= BLOCK
        assert c['written'] + len(raw) <= c['bytes']
        self.send(raw)
        c['hash'].update(raw)
        c['written'] += len(raw)

    def close(self):
        c = self.current
        assert c is not None
        assert c['written'] == c['bytes'] and c['hash'].hexdigest() == c['sha256']
        self.current = None

    def finish(self, proof):
        assert self.current is None and not self.finished
        _write_all(self.stream, _header({'type': 'complete', 'proof': proof,
                   'preceding_wire_bytes': self.count,
                   'preceding_wire_sha256': self.h.hexdigest()}))
        self.finished = True
        self.stream.flush()


class BatchWireReader:
    def __init__(self, stream, maximum):
        self.stream, self.maximum = stream, maximum
        self.h = hashlib.sha256()
        self.count = 0

    def read(self, n):
        assert 0 < n <= BLOCK
        raw = self.stream.read(n)
        assert raw, 'truncated original-source wire'
        assert len(raw) <= n
        self.count += len(raw)
        assert self.count <= self.maximum, 'extra wire payload'
        self.h.update(raw)
        return raw

    def header(self):
        raw = bytearray()
        while len(raw) < MAX_HEADER:
            b = self.read(1)
            raw.extend(b)
            if b == b'\n':
                value = json.loads(raw)
                assert type(value) is dict
                return value
        raise AssertionError('oversized wire header')


def receive_original_batch_members(stream, inventory, sequences, output, reserve_bytes,
                             inventory_contract):
    """Transport success requires a separate actual process-exit check by caller."""
    expected, directories, selected = inventory_contract(inventory, sequences)
    sequences = list(sequences)
    required = sum(r['bytes'] for r in selected.values())
    assert type(reserve_bytes) is int and reserve_bytes >= 0
    output = Path(output).absolute()
    assert output.is_relative_to(BASE), 'external experiment storage required'
    assert not any(p.is_symlink() for p in (output, *output.parents))
    assert output.parent.is_dir() and not output.exists()
    assert shutil.disk_usage(output.parent).free > required + reserve_bytes
    reader = BatchWireReader(stream, required + (len(selected)+2)*MAX_HEADER)
    assert reader.header() == {'type': 'batch_start', 'sequences': list(sequences),
           'archive_bytes': inventory['archive_bytes'],
           'archive_sha256': inventory['archive_sha256']}
    output.mkdir()
    for sid in sequences:
        (output/sid).mkdir()
    found = {}
    try:
        while True:
            before_count, before_sha = reader.count, reader.h.hexdigest()
            row = reader.header()
            if row.get('type') == 'complete':
                assert set(found) == set(selected)
                assert row['preceding_wire_bytes'] == before_count
                assert row['preceding_wire_sha256'] == before_sha
                proof = row['proof']
                assert proof['sequences'] == sequences
                assert proof['complete_archive_bytes'] == inventory['archive_bytes']
                assert proof['complete_archive_sha256'] == inventory['archive_sha256']
                assert proof['all_original_file_members_SHA_passed'] == len(expected)
                assert proof['all_original_directory_members_checked'] == len(directories)
                members = proof['selected_members']
                assert len(members) == len(selected) and {r['name'] for r in members} == set(selected)
                for r in members:
                    pin = selected[r['name']]
                    assert r['bytes'] == pin['bytes'] and r['sha256'] == pin['sha256']
                    assert r['path'] == str(PurePosixPath(*PurePosixPath(r['name']).parts[1:]))
                assert proof['selected_payload_bytes'] == required
                assert proof['selected_payload_materialized_on_sender'] is False
                assert not reader.stream.read(1), 'trailing wire data'
                break
            assert row.get('type') == 'file'
            name = row['name']
            assert name in selected and name not in found
            pin = selected[name]
            assert row['bytes'] == pin['bytes'] and row['sha256'] == pin['sha256']
            f = output/PurePosixPath(name).parts[1]/PurePosixPath(name).name
            h = hashlib.sha256()
            remaining = row['bytes']
            with f.open('xb') as target:
                while remaining:
                    raw = reader.read(min(BLOCK, remaining))
                    assert shutil.disk_usage(output).free > reserve_bytes + len(raw)
                    _write_all(target, raw)
                    h.update(raw)
                    remaining -= len(raw)
            assert f.stat().st_size == pin['bytes'] and h.hexdigest() == pin['sha256']
            found[name] = {'archive_member': name, 'path': str(f),
                           'bytes': pin['bytes'], 'sha256': pin['sha256']}
        for name, row in found.items():
            h = hashlib.sha256()
            with Path(row['path']).open('rb') as source:
                for raw in iter(lambda: source.read(BLOCK), b''):
                    h.update(raw)
            assert h.hexdigest() == selected[name]['sha256']
        result = {'at': datetime.datetime.now().astimezone().isoformat(),
                  'sequences': list(sequences), 'all_selected_original_member_SHA_reread': True,
                  'files': list(found.values()), 'payload_bytes': required,
                  'whole_archive_proof': proof,
                  'actual_SSH_exit0_and_registered_artifact_recheck_still_required': True,
                  'numeric_use_admitted': False, 'source_deleted': False}
        with (output/'wire-readback-pending-exit-and-registration.json').open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return result
    except BaseException as error:
        with (output/'wire-failure-preserved.json').open('x') as f:
            json.dump({'error_type': type(error).__name__, 'partial_files_preserved': True,
                       'numeric_use_admitted': False, 'automatic_retry': False}, f)
        raise
