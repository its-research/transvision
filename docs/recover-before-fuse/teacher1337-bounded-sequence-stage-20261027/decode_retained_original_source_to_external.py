"""Restore all seven original members on external storage; never admit numerics."""
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
BLOCK = 1024**2


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    path = Path(path).absolute()
    assert path.is_relative_to(BASE)
    assert not any(p.is_symlink() for p in (path, *path.parents))
    return path


def load_module(name, path, expected):
    assert sha(ordinary(path)) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dependencies():
    original = load_module('original_source_inventory_only', P/'rank2-sequence0084-original-source-preparation/stream_original_archive_selected_sequence.py',
                           'e252d6b227e95aa528e2ccbfc01559471775f8346b4db90b5949efdfcb58dc12')
    decoder = load_module('strict_original_source_decoder', P/'strict_single_xz_range_reader.py',
                          '98b680e116d7aa76ecb08d514584bff12a478e7c3145f3c1720b11ee04ca586e')
    return original, decoder.StrictSingleXZReader


def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def restore(inventory, sequence, receipt, source, output, reserve_bytes):
    original, Reader = dependencies()
    expected, directories, selected = original.inventory_contract(inventory, sequence)
    assert receipt['sequence'] == sequence
    assert receipt['complete_archive_bytes'] == inventory['archive_bytes']
    assert receipt['complete_archive_sha256'] == inventory['archive_sha256']
    assert receipt['all_original_file_members_SHA_passed'] == len(expected)
    assert receipt['all_original_directory_members_checked'] == len(directories)
    assert receipt['retained_encoding'] == 'single_XZ6_CRC64'
    rows = receipt['selected_members']
    assert len(rows) == len(selected) == 7
    assert {r['name'] for r in rows} == set(selected)
    required = sum(r['bytes'] for r in selected.values())
    assert receipt['selected_payload_bytes'] == required
    source, output = ordinary(source), ordinary(output)
    assert source.is_dir() and output.parent.is_dir() and not output.exists()
    assert type(reserve_bytes) is int and reserve_bytes >= 0
    assert shutil.disk_usage(output.parent).free > required + reserve_bytes
    for row in rows:
        pin = selected[row['name']]
        assert row['bytes'] == pin['bytes'] and row['sha256'] == pin['sha256']
        assert row['path'] == PurePosixPath(row['name']).name + '.xz'
        f = ordinary(source/row['path'])
        encoded = row['retained_encoding']
        assert encoded['decoded_bytes'] == pin['bytes']
        assert encoded['single_XZ_frame_CRC64_and_exact_EOF_passed'] is True
        assert type(encoded['encoded_bytes']) is int and encoded['encoded_bytes'] > 0
        assert f.is_file() and f.stat().st_size == encoded['encoded_bytes']
        assert sha(f) == encoded['encoded_sha256']
    output.mkdir()
    decoded_rows = []
    try:
        for row in rows:
            src = ordinary(source/row['path'])
            before = identity(src)
            target = output/PurePosixPath(row['name']).name
            h = hashlib.sha256()
            with src.open('rb') as stream, target.open('xb') as destination:
                reader = Reader(stream, row['bytes'])
                for block in iter(lambda: reader.read(BLOCK), b''):
                    assert shutil.disk_usage(output).free > reserve_bytes + len(block)
                    destination.write(block)
                    h.update(block)
                assert reader.complete_encoding_proof() == row['retained_encoding']
                destination.flush()
                os.fsync(destination.fileno())
            assert before == identity(src)
            assert target.stat().st_size == row['bytes']
            assert h.hexdigest() == sha(target) == row['sha256']
            decoded_rows.append({'archive_member': row['name'], 'path': str(target),
                                 'bytes': row['bytes'], 'sha256': row['sha256']})
        result = {'at': datetime.datetime.now().astimezone().isoformat(), 'sequence': sequence,
                  'all7_decoded_original_member_SHA_reread_passed': True,
                  'decoded_payload_bytes': required, 'files': decoded_rows,
                  'original_archive_sha256': inventory['archive_sha256'],
                  'registered_artifact_identity_recheck_still_required': True,
                  'numeric_use_admitted': False, 'numeric_execution': False,
                  'original_and_compressed_source_preserved': True, 'automatic_retry': False}
        save(output/'decoded-original7-pending-registered-and-numeric-admission.json', result)
        return result
    except BaseException as error:
        save(output/'decode-failure-preserved.json', {'error_type': type(error).__name__,
             'all_partial_outputs_preserved': True, 'numeric_use_admitted': False,
             'original_and_compressed_source_preserved': True, 'automatic_retry': False})
        raise


def main():
    ap = argparse.ArgumentParser()
    for name in ('inventory', 'receipt', 'source', 'output'):
        ap.add_argument('--'+name, type=Path, required=True)
    for name in ('inventory-sha256', 'receipt-sha256', 'sequence'):
        ap.add_argument('--'+name, required=True)
    ap.add_argument('--reserve-bytes', type=int, default=120*1024**3)
    a = ap.parse_args()
    assert a.reserve_bytes >= 120*1024**3
    assert sha(ordinary(a.inventory)) == a.inventory_sha256
    assert sha(ordinary(a.receipt)) == a.receipt_sha256
    print(json.dumps(restore(json.loads(a.inventory.read_bytes()), a.sequence,
          json.loads(a.receipt.read_bytes()), a.source, a.output, a.reserve_bytes)))


if __name__ == '__main__':
    main()
