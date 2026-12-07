"""Verify the frozen batch wire on Linux, retaining receipts but no payload.

The caller must pin the unchanged original HTTP/archive/wire implementation,
the original registered inventory, and obtain the specific retrieval grant.
Canonical-source verification does not verify unused copies held on Mac and
does not replace any teacher oracle, registered-artifact recheck, or final join.
"""
import hashlib
import json
import platform

BLOCK = 1024**2
MAX_HEADER = 16 * 1024


class VerifyOnlyBatchWire:
    def __init__(self, inventory, sequences, selected):
        assert platform.system() == 'Linux', 'No Mac source computation'
        self.inventory = inventory
        self.sequences = list(sequences)
        self.selected = selected
        self.header = bytearray()
        self.started = False
        self.finished = False
        self.current = None
        self.members = {}
        self.wire_hash = hashlib.sha256()
        self.wire_bytes = 0
        self.original_proof = None

    def _count_wire(self, raw):
        self.wire_hash.update(raw)
        self.wire_bytes += len(raw)

    def _finish_member(self):
        c = self.current
        assert c is not None and c['remaining'] == 0
        assert c['digest'].hexdigest() == c['sha256']
        self.members[c['name']] = {'bytes': c['bytes'], 'sha256': c['sha256']}
        self.current = None

    def _accept_header(self, raw):
        row = json.loads(raw)
        assert type(row) is dict
        if not self.started:
            assert row == dict(type='batch_start', sequences=self.sequences,
                               archive_bytes=self.inventory['archive_bytes'],
                               archive_sha256=self.inventory['archive_sha256'])
            self._count_wire(raw)
            self.started = True
            return
        if row.get('type') == 'file':
            assert set(row) == {'type', 'name', 'bytes', 'sha256'}
            name = row['name']
            assert name in self.selected and name not in self.members
            expected = self.selected[name]
            assert type(row['bytes']) is int and row['bytes'] >= 0
            assert (row['bytes'], row['sha256']) == (expected['bytes'], expected['sha256'])
            self._count_wire(raw)
            self.current = dict(name=name, bytes=row['bytes'], remaining=row['bytes'],
                                sha256=row['sha256'], digest=hashlib.sha256())
            if self.current['remaining'] == 0:
                self._finish_member()
            return
        assert set(row) == {'type', 'proof', 'preceding_wire_bytes', 'preceding_wire_sha256'}
        assert row['type'] == 'complete' and set(self.members) == set(self.selected)
        assert row['preceding_wire_bytes'] == self.wire_bytes
        assert row['preceding_wire_sha256'] == self.wire_hash.hexdigest()
        proof = row['proof']
        assert proof['sequences'] == self.sequences
        assert proof['complete_archive_bytes'] == self.inventory['archive_bytes']
        assert proof['complete_archive_sha256'] == self.inventory['archive_sha256']
        assert proof['all_original_file_members_SHA_passed'] == len(self.inventory['files'])
        selected = {x['name']: {'bytes': x['bytes'], 'sha256': x['sha256']}
                    for x in proof['selected_members']}
        assert len(selected) == len(proof['selected_members']) and selected == self.members
        assert proof['selected_payload_bytes'] == sum(x['bytes'] for x in self.members.values())
        assert proof['source_archive_materialized'] is False
        assert proof['selected_payload_materialized_on_sender'] is False
        assert proof['numeric_execution'] is False and proof['source_deleted'] is False
        assert proof['automatic_retry'] is False
        self.original_proof = proof
        self.finished = True

    def write(self, raw):
        view = memoryview(raw)
        assert 0 < len(view) <= BLOCK and not self.finished
        offset = 0
        while offset < len(view):
            assert not self.finished, 'Trailing bytes after complete wire receipt'
            if self.current is not None:
                n = min(self.current['remaining'], len(view) - offset)
                chunk = view[offset:offset+n]
                self._count_wire(chunk)
                self.current['digest'].update(chunk)
                self.current['remaining'] -= n
                offset += n
                if self.current['remaining'] == 0:
                    self._finish_member()
            else:
                # Header buffering is bounded independently of payload size.
                b = view[offset]
                self.header.append(b)
                offset += 1
                assert len(self.header) <= MAX_HEADER
                if b == 10:
                    line = bytes(self.header)
                    self.header.clear()
                    self._accept_header(line)
        return len(view)

    def flush(self):
        assert self.finished and self.current is None and not self.header

    def proof(self):
        self.flush()
        return dict(
            canonical_registered_source_selected_stream_SHA_passed=True,
            original_frozen_producer_proof=self.original_proof,
            independently_received_members=self.members,
            preceding_wire_bytes=self.wire_bytes,
            preceding_wire_sha256=self.wire_hash.hexdigest(),
            receiver_payload_files_created=False,
            source_archive_materialized=False,
            Mac_payload_currentness_verified=False,
            registered_artifact_after_stream_recheck_required=True,
            source_protocol_final_join_still_required=True,
            numeric_or_model_executed=False, source_deleted=False,
            full_scoped_acceptance=False, automatic_retry=False)


def verify_archive_stream(stream, inventory, sequences, pinned_engine, progress=None):
    """Fixture-capable path; no HTTP request and no source payload file writes."""
    _, _, selected = pinned_engine.inventory_contract(inventory, sequences)
    receiver = VerifyOnlyBatchWire(inventory, sequences, selected)
    producer = pinned_engine.stream_members_to_wire(stream, inventory, sequences,
                                                  receiver, progress)
    proof = receiver.proof()
    assert proof['original_frozen_producer_proof'] == producer
    return proof


def verify_http_archive(url, headers_in_memory, inventory, sequences, pinned_engine,
                        progress=None):
    """Caller requires admission/once grant and registry checks before and after."""
    _, _, selected = pinned_engine.inventory_contract(inventory, sequences)
    receiver = VerifyOnlyBatchWire(inventory, sequences, selected)
    producer = pinned_engine.read_original_http_archive_batch_to_wire(
        url, headers_in_memory, inventory, sequences, receiver, progress)
    proof = receiver.proof()
    assert proof['original_frozen_producer_proof'] == producer
    return proof
