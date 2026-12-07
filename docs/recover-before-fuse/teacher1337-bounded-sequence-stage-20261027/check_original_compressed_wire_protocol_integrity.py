"""Wire integrity controls, independently of SSH and scientific acceptance."""
from pathlib import Path
import copy
import gzip
import lzma
from single_xz_original_wire_stream import BoundedSingleXZReader
import hashlib
import importlib.util
import io
import json
import tempfile
import original_source_member_wire as wire
import stream_original_archive_selected_sequence_wire as source

P = Path(__file__).resolve().parent


def main():
    spec = importlib.util.spec_from_file_location('source_fixture_inputs', P/'check_original_direct_wire_source_fixtures.py')
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    archive = gzip.compress(fixture.tar_bytes(), mtime=0)
    inv = fixture.inventory(archive)
    transport = io.BytesIO()
    source.stream_members_to_wire(io.BytesIO(archive), inv, '0087', transport)
    payload = transport.getvalue()
    root = Path(tempfile.mkdtemp(prefix='original-compressed-wire-integrity-', dir=P))
    checks = []

    def receive(label, data, stream_factory=io.BytesIO):
        return wire.receive_original_members(BoundedSingleXZReader(stream_factory(lzma.compress(data,check=lzma.CHECK_CRC64)), 64*1024+sum(r['bytes'] for r in inv['files'] if '/0087/' in r['name'])), inv, '0087', root/label,
                                             0, source.inventory_contract)

    def positive(label, data, stream_factory=io.BytesIO):
        result = receive(label, data, stream_factory)
        assert result['all7_original_member_SHA_reread'] and result['numeric_use_admitted'] is False
        for row in result['files']:
            assert Path(row['path']).read_bytes() == fixture.files[row['archive_member']]
        checks.append(label)

    def reject(label, data):
        try:
            receive(label, data)
        except (AssertionError, ValueError, EOFError):
            assert not (root/label/'wire-readback-pending-exit-and-registration.json').exists()
            checks.append(label)
            return
        raise AssertionError('wire anomaly admitted: '+label)

    positive('complete_original7', payload)

    class Fragmented(io.BytesIO):
        def read(self, n=-1):
            assert n > 0
            return super().read(min(n, 3))

    positive('fragmented_reads', payload, Fragmented)

    class ShortWrites(io.BytesIO):
        def write(self, b):
            return super().write(b[:3])

    short = ShortWrites()
    source.stream_members_to_wire(io.BytesIO(archive), inv, '0087', short)
    positive('short_sender_writes', short.getvalue())
    reject('truncated_terminal', payload[:-8])
    reject('trailing_wire_data', payload+b'x')
    reject('oversized_header', b'x'*wire.MAX_HEADER+b'\n')

    def frames(data):
        f = io.BytesIO(data)
        out = []
        while True:
            h = json.loads(f.readline())
            body = f.read(h['bytes']) if h['type'] == 'file' else b''
            out.append([h, body])
            if h['type'] == 'complete':
                assert not f.read(1)
                return out

    original = frames(payload)

    def encode(parts, repair_transport=True):
        result = bytearray()
        for h, body in parts:
            h = copy.deepcopy(h)
            if h['type'] == 'complete' and repair_transport:
                h['preceding_wire_bytes'] = len(result)
                h['preceding_wire_sha256'] = hashlib.sha256(result).hexdigest()
            result.extend(wire._header(h))
            result.extend(body)
        return bytes(result)

    p = copy.deepcopy(original)
    p[1][1] = b'x'+p[1][1][1:]
    reject('changed_member_with_repaired_wire_digest', encode(p))
    p = copy.deepcopy(original)
    p[1][0]['name'] = 'rank-3/0087/../../outside'
    reject('path_escape', encode(p))
    p = copy.deepcopy(original)
    p.insert(2, copy.deepcopy(p[1]))
    reject('duplicate_member', encode(p))
    p = copy.deepcopy(original)
    del p[1]
    reject('missing_member', encode(p))
    p = copy.deepcopy(original)
    p[-1][0]['proof']['complete_archive_sha256'] = '0'*64
    reject('wrong_original_archive_SHA', encode(p))
    p = copy.deepcopy(original)
    p[-1][0]['proof']['all_original_file_members_SHA_passed'] = 41
    reject('incomplete_unselected_original_coverage', encode(p))
    p = copy.deepcopy(original)
    p[-1][0]['preceding_wire_sha256'] = '0'*64
    reject('wrong_wire_digest', encode(p, False))
    p = copy.deepcopy(original)
    p[0][0]['sequence'] = '0000'
    reject('wrong_sequence', encode(p))
    p = copy.deepcopy(original)
    p[-1][0]['proof']['selected_payload_materialized_on_sender'] = True
    reject('sender_payload_spooled_claim_refused', encode(p))
    record = {'checks_passed': len(checks), 'checks': checks,
              'wire_module_sha256': hashlib.sha256((P/'original_source_member_wire.py').read_bytes()).hexdigest(),
              'source_engine_sha256': hashlib.sha256((P/'stream_original_archive_selected_sequence_wire.py').read_bytes()).hexdigest(),
              'test_entry_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'fixture_output': str(root), 'real_SSH_or_archive_qualified': False,
              'numeric_execution': False, 'sources_deleted': False}
    with (P/'original-source-compressed-wire-protocol-integrity-controls-20261028.json').open('x') as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
