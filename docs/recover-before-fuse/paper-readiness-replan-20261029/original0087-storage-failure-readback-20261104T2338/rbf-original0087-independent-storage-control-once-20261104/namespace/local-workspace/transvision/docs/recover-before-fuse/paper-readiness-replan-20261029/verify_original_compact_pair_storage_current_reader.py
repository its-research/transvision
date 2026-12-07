"""UNQUALIFIED storage-check candidate using the current qualified byte reader.

Only the reader source binding differs from the archived storage checker. Full
raw witness bytes, typed rows, schema/order and source SHA checks are retained.
Do not execute on Mac. No numerical or cohort qualification follows from this.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sqlite3
import sys
import zlib

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
TOOLS = P.parents[2]/'tools/event_track_v2x'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for raw in iter(lambda: f.read(1024**2), b''):
            h.update(raw)
    return h.hexdigest()


def ordinary(path):
    p = Path(path).absolute()
    assert p.is_relative_to(BASE) and p.is_file()
    assert not any(q.is_symlink() for q in (p, *p.parents))
    assert not any(Path(str(p)+s).exists() for s in ('-wal','-journal','-shm'))
    return p


def dependencies():
    reader_path = TOOLS/'compact_teacher_reader.py'
    verifier_path = TOOLS/'verify_compact_teacher_collection.py'
    assert sha(ordinary(reader_path)) == '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
    assert sha(ordinary(verifier_path)) == 'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4'
    sys.path.insert(0, str(TOOLS))
    import compact_teacher_reader as reader
    assert Path(reader.__file__).resolve() == reader_path.resolve()
    spec = importlib.util.spec_from_file_location('frozen_independent_typed_table_digest', verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    return reader, verifier.table_digest


def verify(source, source_sha, compact, compact_sha, receipt_path, receipt_sha,
           progress=lambda row: None):
    source, compact, receipt_path = map(ordinary, (source, compact, receipt_path))
    assert source != compact
    assert sha(source) == source_sha and sha(compact) == compact_sha
    assert sha(receipt_path) == receipt_sha
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt['source_sha256'] == source_sha and receipt['output_sha256'] == compact_sha
    assert receipt['source_bytes'] == source.stat().st_size
    assert receipt['output_bytes'] == compact.stat().st_size
    assert receipt['all_witness_raw_bytes_equal'] is True
    assert receipt['scientific_acceptance'] is False
    assert receipt['original_database_byte_identity'] is False
    assert receipt['codec_sha256'] == 'a7e8a12ccd5bc1e063b9c7c6e1262a525a9783fa377bbd81448ecfe148551895'
    reader, table_digest = dependencies()
    src = sqlite3.connect(source.as_uri()+'?mode=ro&immutable=1', uri=True)
    dst = sqlite3.connect(compact.as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        assert src.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert dst.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        query = "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"
        schema = src.execute(query).fetchall()
        copied = [r for r in dst.execute(query).fetchall() if r[1] != 'priority_witness_chunks']
        assert copied == schema
        tables = {r[1] for r in schema if r[0] == 'table'}
        assert 'priority_probe_witnesses' in tables
        assert tables-{'priority_probe_witnesses'} == set(receipt['tables'])
        checked_tables = {}
        for name in sorted(tables-{'priority_probe_witnesses'}):
            left, right = table_digest(src, name), table_digest(dst, name)
            assert left == right == receipt['tables'][name], name
            checked_tables[name] = left
            progress({'stage':'independent_original_compact_table', 'table':name,
                      'rows':left['rows']})
        keys = dst.execute('SELECT sha,raw_bytes FROM priority_probe_witnesses ORDER BY rowid')
        count = 0
        for key, size, payload in src.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY rowid'):
            assert keys.fetchone() == (key, size)
            assert type(size) is int and size >= 0
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload, size+1)
            assert len(raw) == size and decoder.eof
            assert not decoder.unused_data and not decoder.unconsumed_tail
            assert hashlib.sha256(raw).hexdigest() == key
            assert reader.decode(dst, key) == raw
            count += 1
            if count % 500 == 0:
                progress({'stage':'independent_original_compact_witness_bytes', 'rows':count})
        assert keys.fetchone() is None and count == receipt['witnesses']
    finally:
        src.close()
        dst.close()
    assert sha(source) == source_sha and sha(compact) == compact_sha
    assert sha(receipt_path) == receipt_sha
    return {'source_sha256':source_sha, 'compact_sha256':compact_sha,
            'storage_receipt_sha256':receipt_sha, 'tables':checked_tables,
            'witnesses':count, 'all_original_witness_bytes_independently_equal':True,
            'all_original_nonwitness_typed_tables_independently_equal':True,
            'schema_and_witness_key_order_preserved':True,
            'source_and_compact_files_preserved':True,
            'producer_codec_imported':False, 'numeric_oracles_called':False,
            'original_database_physical_byte_identity':False,
            'scientific_acceptance':False, 'full_teacher_target_acceptance':False}


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize, 'Linux only; no Mac computation'
    ap = argparse.ArgumentParser()
    for name in ('source','compact','storage-receipt','output'):
        ap.add_argument('--'+name, type=Path, required=True)
    for name in ('source-sha256','compact-sha256','receipt-sha256'):
        ap.add_argument('--'+name, required=True)
    a = ap.parse_args()
    assert a.output.is_absolute() and a.output.is_relative_to(BASE) and not a.output.exists()
    assert not any(q.is_symlink() for q in (a.output,*a.output.parents))
    result = verify(a.source,a.source_sha256,a.compact,a.compact_sha256,
                    a.storage_receipt,a.receipt_sha256,
                    progress=lambda row:print(json.dumps(row),flush=True))
    with a.output.open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps({'independent_storage_only_passed':True, 'output':str(a.output)}))


if __name__ == '__main__':
    main()
