"""Exercise snapshot -> compact storage on sealed real rows, without a replay."""
import ast
import hashlib
import importlib.util
import json
import sqlite3
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = HERE.parent / 'teacher-probe-snapshot-candidate-20261021'
sys.path.insert(0, str(SNAP))
import check_real_snapshot_pairs as pairs


def load_codec(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def store_method(path, codec):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_store_witness')
    env = {'time': time, 'canonical': codec.canonical, 'store': codec.store}
    if hasattr(codec, 'store_with_size'):
        env['store_with_size'] = codec.store_with_size
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), env)
    return env['_store_witness']


def main():
    binding = json.loads((HERE / 'full-runtime-source-binding.json').read_text())
    for row in binding['files']:
        for variant in ('original', 'candidate'):
            assert pairs.digest(HERE / ('runtime-' + variant) / row['path']) == row[variant + '_sha256']
    roots = [HERE / ('runtime-' + v) / 'transvision/models/event_track_v2x' for v in ('original', 'candidate')]
    codecs = [load_codec(root / 'compact_witness_storage.py', 'combined_codec_' + str(i))
              for i, root in enumerate(roots)]
    stores = [store_method(root / 'compact_teacher_probe_witness.py', codec) for root, codec in zip(roots, codecs)]
    integrations = []

    def check_store(value):
        raw = pairs.canonical(value)
        expected_sha = hashlib.sha256(raw).hexdigest()
        states = []
        try:
            for codec, store in zip(codecs, stores):
                db = sqlite3.connect(':memory:')
                state = types.SimpleNamespace(db=db, _witness_encoding_seconds=0., _witness_peak_raw_encoding_bytes=0)
                states.append(state)
                codec.create_tables(db)
                db.execute('SAVEPOINT check_storage')
                assert store(state, value) == expected_sha
                assert codec.read(db, expected_sha) == raw
                assert store(state, value) == expected_sha
                assert state._witness_peak_raw_encoding_bytes == len(raw)
            tables = [r[0] for r in states[0].db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            assert tables == [r[0] for r in states[1].db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            for table in tables:
                assert table in ('priority_probe_witnesses', 'priority_witness_chunks')
                rows = [s.db.execute('SELECT * FROM ' + table + ' ORDER BY 1').fetchall() for s in states]
                assert rows[0] == rows[1]
            for s in states:
                s.db.execute('ROLLBACK TO check_storage')
                s.db.execute('RELEASE check_storage')
                assert all(s.db.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 0 for table in tables)
            integrations.append({'snapshot_sha256': expected_sha, 'raw_bytes': len(raw),
                                 'stored_SQL_rows_identical': True, 'decoded_bytes_identical': True,
                                 'duplicate_store_identical': True, 'peak_byte_accounting_identical': True,
                                 'rollback_removed_witness_and_chunks': True})
        finally:
            for s in states:
                s.db.close()

    original_compare = pairs.compare_pair

    def combined_compare(before, after, old, new):
        def checked_new(self, kernel, **kwargs):
            value = new(self, kernel, **kwargs)
            check_store(value)
            return value
        return original_compare(before, after, old, checked_new)

    pairs.HERE = HERE
    pairs.compare_pair = combined_compare
    pairs.main()
    assert len(integrations) == 9
    for row in binding['files']:
        for variant in ('original', 'candidate'):
            assert pairs.digest(HERE / ('runtime-' + variant) / row['path']) == row[variant + '_sha256']
    report = {'kind': 'combined_snapshot_and_compact_storage_real_saved_row_controls',
              'source_binding_sha256': pairs.digest(HERE / 'full-runtime-source-binding.json'),
              'real_snapshot_report_sha256': pairs.digest(HERE / 'real-snapshot-storage-comparison.json'),
              'integration_checks': integrations, 'real_probe_pairs': 3,
              'scope': 'Storage methods only on previously sealed before/after rows; no search, model, teacher target or action recomputation',
              'local_environment': 'macOS; no A100 timing inference', 'full_event_parity': False,
              'teacher_modified': False, 'deployment_ready': False,
              'control_script_sha256': pairs.digest(Path(__file__)),
              'support_script_sha256': pairs.digest(Path(pairs.__file__))}
    with (HERE / 'combined-storage-controls.json').open('x') as f:
        json.dump(report, f, indent=2); f.write('\n')
    print(json.dumps({'real_probe_pairs': 3, 'integration_checks': len(integrations), 'all_passed': True}), flush=True)


if __name__ == '__main__':
    main()
