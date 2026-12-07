"""Deterministic transport admission fixtures; no real source or model execution."""
from pathlib import Path
import gzip
import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile

P = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('full_original_stream', P / 'stream_original_archive_selected_sequence_wire.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
from original_source_member_wire import receive_original_members
from single_xz_original_wire_stream import SingleXZWriter,BoundedSingleXZReader

def wire_fixture(stream, inventory, sequence, output, reserve_bytes):
    wire = io.BytesIO()
    encoder = SingleXZWriter(wire)
    result = m.stream_members_to_wire(stream, inventory, sequence, encoder)
    decoder = BoundedSingleXZReader(io.BytesIO(wire.getvalue()), result['selected_payload_bytes']+64*1024)
    receive_original_members(decoder, inventory, sequence, output,
                             reserve_bytes, m.inventory_contract)
    assert decoder.proof() == encoder.proof()
    return result

m.stream_members = wire_fixture

hash_bytes = lambda b: hashlib.sha256(b).hexdigest()
SIDS = ('0008', '0030', '0041', '0057', '0087', '0094')
NAMES = ('audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
         'resources.json', 'sequence-0.sqlite', 'timings.json')
files = {f'rank-3/{s}/{n}': (s + ':' + n + '\n').encode() for s in SIDS for n in NAMES}
dirs = ['rank-3'] + ['rank-3/' + s for s in SIDS]


def tar_bytes(values=None, extra=None, omit=None, duplicate_directory=False):
    values = files if values is None else values
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for d in dirs + ([dirs[0]] if duplicate_directory else []):
            a = tarfile.TarInfo(d)
            a.type = tarfile.DIRTYPE
            tar.addfile(a)
        for name, raw in values.items():
            if name == omit:
                continue
            a = tarfile.TarInfo(name)
            a.size = len(raw)
            tar.addfile(a, io.BytesIO(raw))
        if extra:
            a, raw = extra
            tar.addfile(a, io.BytesIO(raw) if raw is not None else None)
    return out.getvalue()


def inventory(raw):
    return {'archive_bytes': len(raw), 'archive_sha256': hash_bytes(raw),
            'unpacked_file_bytes': sum(map(len, files.values())), 'members': 49,
            'files': [{'name': n, 'bytes': len(b), 'sha256': hash_bytes(b)}
                      for n, b in files.items()]}


def main():
    root = Path(tempfile.mkdtemp(prefix='original-compressed-source-fixtures-', dir=P))
    good = gzip.compress(tar_bytes(), mtime=0)
    inv = inventory(good)
    passed = []
    result = m.stream_members(io.BytesIO(good), inv, '0087', root / 'good', 0)
    assert result['all_original_file_members_SHA_passed'] == 42
    assert result['all_original_directory_members_checked'] == 7
    assert result['complete_archive_sha256'] == hash_bytes(good)
    assert {x['path'] for x in result['selected_members']} == set(NAMES)
    for name in NAMES:
        assert (root / 'good' / name).read_bytes() == files['rank-3/0087/' + name]
    passed.append('full49_archive_and_all42_SHA_with_selected7_exact')

    def reject(label, raw, expected=None):
        target = root / label
        try:
            m.stream_members(io.BytesIO(raw), expected or inventory(raw), '0087', target, 0)
        except (AssertionError, OSError, EOFError, tarfile.TarError, ValueError):
            assert not (target / 'stream-verified-pending-registered-recheck.json').exists()
            passed.append(label)
            return
        raise AssertionError('bad source admitted: ' + label)

    changed = dict(files)
    key = 'rank-3/0094/timings.json'
    changed[key] = b'x' * len(changed[key])
    reject('late_unselected_file_SHA_mismatch', gzip.compress(tar_bytes(changed), mtime=0))
    bad_inv = dict(inv, archive_sha256='0' * 64)
    reject('whole_compressed_SHA_mismatch', good, bad_inv)
    reject('truncated_gzip_footer', good[:-5])
    reject('missing_selected_file', gzip.compress(tar_bytes(omit='rank-3/0087/plan.json'), mtime=0))
    a = tarfile.TarInfo('rank-3/0087/plan.json')
    a.size = len(files[a.name])
    reject('duplicate_regular_member', gzip.compress(tar_bytes(extra=(a, files[a.name])), mtime=0))
    a = tarfile.TarInfo('rank-3/0087/extra')
    a.size = 1
    reject('extra_regular_member', gzip.compress(tar_bytes(extra=(a, b'x')), mtime=0))
    a = tarfile.TarInfo('rank-3/0087/link')
    a.type = tarfile.SYMTYPE
    a.linkname = '/etc/passwd'
    reject('symlink_member', gzip.compress(tar_bytes(extra=(a, None)), mtime=0))
    a = tarfile.TarInfo('rank-3/0087/../../outside')
    a.size = 1
    reject('parent_path_member', gzip.compress(tar_bytes(extra=(a, b'x')), mtime=0))
    reject('duplicate_directory', gzip.compress(tar_bytes(duplicate_directory=True), mtime=0))
    reject('extra_compressed_bytes', good, dict(inv, archive_bytes=len(good) - 1))
    reject('short_registered_byte_count', good, dict(inv, archive_bytes=len(good) + 1))
    # Hidden duplicate after a valid tar EOF must be seen, not silently ignored.
    hidden = gzip.compress(tar_bytes() + tar_bytes(), mtime=0)
    reject('hidden_members_after_tar_zero_padding', hidden)
    assert len(passed) == 13
    record = {'software_transport_fixture_checks': passed, 'checks_passed': len(passed),
              'candidate_sha256': m.digest(P / 'stream_original_archive_selected_sequence_wire.py'),
              'fixtures_output': str(root), 'real_network_read': False,
              'real_original_archive_accepted': False, 'numeric_execution': False}
    with (P / 'original-compressed-wire-transport-software-checks-20261028.json').open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
