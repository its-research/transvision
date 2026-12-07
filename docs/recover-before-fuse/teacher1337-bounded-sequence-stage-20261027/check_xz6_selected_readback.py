"""Exercise the actual decoder, range receiver, original SHA check and reassembly."""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import lzma

P = Path(__file__).resolve().parent
entry = P / 'parallel_original_selected_readback_xz6_candidate.py'
spec = importlib.util.spec_from_file_location('xz_candidate_under_test', entry)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ROOT = P / 'xz6-range-readback-integrity-fixtures-20261028'
assert not ROOT.exists()
ROOT.mkdir()
lengths = [4*1024**2+19, 0, 1, 4095, 4096, 4*1024**2+8193, 4097]
data = {name: (bytes(range(256)) * (n//256+1))[:n]
        for name, n in zip(sorted(m.NAMES), lengths)}
expected = {name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
            for name, raw in data.items()}
groups = m.partitions(expected)


def encode(raw, check=lzma.CHECK_CRC64):
    return lzma.compress(raw, format=lzma.FORMAT_XZ, check=check, preset=6)


class FragmentedPipe(io.BytesIO):
    def read(self, n=-1):
        return super().read(min(n, 31))


def receive(label, alter=None, fragmented=False):
    directory = ROOT / label
    directory.mkdir()
    rows = []
    for lane, ranges in enumerate(groups):
        raw = b''.join(data[r['name']][r['offset']:r['offset']+r['bytes']]
                       for r in ranges)
        encoded = encode(raw)
        if alter and lane == 0:
            encoded = alter(encoded, raw)
        pipe = FragmentedPipe(encoded) if fragmented else io.BytesIO(encoded)
        decoder = m.StrictSingleXZReader(pipe, len(raw))
        local = m.consume(decoder, ranges, directory, lane)
        proof = decoder.complete_encoding_proof()
        assert proof['encoded_bytes'] == len(encoded)
        assert proof['encoded_sha256'] == hashlib.sha256(encoded).hexdigest()
        pins = [{'name': r['name'], 'offset': r['offset'], 'bytes': r['bytes'],
                 'sha256': hashlib.sha256(data[r['name']][r['offset']:r['offset']+r['bytes']]).hexdigest()}
                for r in ranges]
        m.check_remote(local, {'ranges': pins, 'source_modified': False,
                               'numeric_execution': False})
        rows.extend(local)
    copied = m.assemble(expected, rows, directory / 'assembled')
    assert len(copied) == 7
    assert all(Path(r['path']).read_bytes() == data[Path(r['path']).name] for r in copied)


passed = []


def reject(label, action):
    try:
        action()
    except (AssertionError, lzma.LZMAError):
        passed.append(label)
        return
    raise AssertionError('Must reject: ' + label)


receive('exact')
passed.append('all seven original full SHA and exact bytes, including empty file')
receive('fragmented', fragmented=True)
passed.append('fragmented encoded reads preserve all seven original files')
empty = m.StrictSingleXZReader(io.BytesIO(encode(b'')), 0)
assert empty.read(1) == b'' and empty.complete_encoding_proof()['decoded_bytes'] == 0
passed.append('one checked empty XZ frame accepted with exact EOF')
reject('truncated checked end marker', lambda: receive('truncated', lambda b, raw: b[:-1]))
reject('missing XZ footer', lambda: receive('footer-missing', lambda b, raw: b[:-12]))
reject('CRC or encoded corruption', lambda: receive('corrupt', lambda b, raw: b[:len(b)//2]+bytes([b[len(b)//2]^1])+b[len(b)//2+1:]))
reject('trailing encoded byte', lambda: receive('trailing', lambda b, raw: b+b'!'))
reject('concatenated empty XZ frame', lambda: receive('concat-empty', lambda b, raw: b+encode(b'')))
reject('concatenated nonempty XZ frame', lambda: receive('concat', lambda b, raw: b+encode(b'!')))
reject('unchecked XZ frame', lambda: receive('unchecked', lambda b, raw: encode(raw, lzma.CHECK_NONE)))
reject('extra decoded byte', lambda: receive('extra-decoded', lambda b, raw: encode(raw+b'!')))
reject('short decoded payload', lambda: receive('short-decoded', lambda b, raw: encode(raw[:-1])))
reject('valid XZ with changed original plaintext SHA', lambda: receive('changed-raw', lambda b, raw: encode(bytes([raw[0]^1])+raw[1:])))
proof = {'entry_sha256': hashlib.sha256(entry.read_bytes()).hexdigest(),
         'decoder_sha256': hashlib.sha256((P/'strict_single_xz_range_reader.py').read_bytes()).hexdigest(),
         'checks_passed': len(passed), 'checks': passed, 'network_contacted': False,
         'large_source_transfer_started': False, 'numerical_execution': False,
         'scientific_acceptance': False, 'live_transfer_changed': False}
path = P / 'xz6-selected-readback-integrity-checks-20261028.json'
assert not path.exists()
path.write_text(json.dumps(proof, indent=2)+'\n')
print(json.dumps(proof))
