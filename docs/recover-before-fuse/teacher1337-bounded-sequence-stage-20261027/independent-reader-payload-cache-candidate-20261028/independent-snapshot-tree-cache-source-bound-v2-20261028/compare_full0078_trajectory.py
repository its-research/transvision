"""Compare frozen and cached independent teacher trajectory on sealed 0078.

Both complete runs use the same source-qualified compact DB, decoder, Python,
and machine. This compares one of six independent checks, not full acceptance
or a formal same-resource paper benchmark. It never changes production code.
"""
from contextlib import nullcontext
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DBDIR = BASE / 'teacher1337-original0078-source-bound-lossless-storage-20261028T0752'
DB = DBDIR / 'sequence0078.compact.sqlite'
STORAGE = DBDIR / 'independent-storage-readback.json'
SEAL = DBDIR / 'source-bound-lossless-storage-complete.json'
REF = BASE / 'teacher1337-original-raw-two-sequence-readback-20261028T0150/sequence0078/output/verification/sequence-numeric-result.json'
TRAJECTORY = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
READER = HERE.parent / 'candidate_reader.py'
CACHE = HERE / 'snapshot_cache.py'
ADAPTER = BASE / 'local-workspace/transvision/tools/event_track_v2x/compact_teacher_oracle_adapter.py'
DB_SHA = '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
RAW_SHA = '9af6d189567bbb2f4abd3554d1409d36a0cbcb59d9095faf7f3cda90b135347b'
PINS = {STORAGE: '94bc076e7d62d95f3e5a0f219f2970adfd9065755581ea08dafcbf64e6f1f602',
        SEAL: '7b0be99d32f0e0b0a147ffd38cff659c5f5a62c87d3fee9a05ac1173c2615075',
        REF: '60609b80e8ef1d495d925540bd0fd4529f6d725c2635c3a62591da1964f50386',
        TRAJECTORY: '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9',
        READER: '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd',
        CACHE: 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e',
        ADAPTER: '8fe811b32ba8a1e41813184a90f5eebb58335f06799affc7b485fb65ed24cdcb'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def source_checks():
    assert not any(p.is_symlink() for p in (DB, *DB.parents))
    assert not any(Path(str(DB) + suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
    assert DB.stat().st_size == 210935808 and sha(DB) == DB_SHA
    for path, expected in PINS.items():
        assert path.is_file() and sha(path) == expected, str(path)
    storage, seal, ref = (json.loads(p.read_bytes()) for p in (STORAGE, SEAL, REF))
    assert storage['source_sha256'] == seal['raw_SQLite_sha256'] == RAW_SHA
    assert storage['compact_sha256'] == seal['compact_SQLite_sha256'] == DB_SHA
    assert seal['independent_storage_proof_sha256'] == PINS[STORAGE]
    assert storage['all_original_witness_bytes_independently_equal']
    assert storage['all_original_nonwitness_typed_tables_independently_equal']
    assert storage['schema_and_witness_key_order_preserved'] and storage['witnesses'] == 4455
    assert ref['original_database_sha256'] == RAW_SHA and ref['unchanged_six_oracles_complete']
    assert ref['numeric']['targets']['events'] == 40 and ref['numeric']['targets']['labels'] == 26352
    return ref['numeric']['targets']


def module_bundle():
    reader = load('compact_teacher_reader', READER)
    sys.modules['compact_teacher_reader'] = reader
    adapter = load('independent_compact_sqlite_adapter', ADAPTER)
    cache = load('bounded_frozen_snapshot_cache_candidate', CACHE)
    trajectory = load('independent_full_0078_trajectory', TRAJECTORY)
    assert trajectory.numeric.ATOL == trajectory.numeric.RTOL == 1e-8
    return reader, adapter, cache, trajectory


def preflight():
    ref = source_checks()
    reader, adapter, cache, trajectory = module_bundle()
    with sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        audit = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=0').fetchone()[0])
        training = audit['allocation_trace'][0]['allocation_training']
        record = training['candidates'][0]
        keys = [record['probe_witness'][k] for k in ('before_sha256', 'after_sha256')]
        values = {k: json.loads(reader.decode(db, k)) for k in keys}
        def witness(key):
            return values[key]
        baseline = trajectory.numeric.verify_candidate(record, training['causal_search_context'], config, witness)
        with cache.installed(trajectory.numeric, max_entries=2) as scoped:
            candidate = trajectory.numeric.verify_candidate(record, training['causal_search_context'], config, witness)
            assert candidate == baseline
        assert scoped.stats()['misses'] > 0
    assert sha(DB) == DB_SHA
    return {'reference_events': ref['events'], 'reference_labels': ref['labels'],
            'first_original_label_exact_under_cache': True,
            'qualified_storage_and_original_report_sha_rechecked': True,
            'does_not_imply_complete_trajectory': True}


def without_timing_and_physical_identity(result):
    return {k: v for k, v in result.items() if k not in ('database_sha256', 'elapsed_seconds', 'max_abs_error')}


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def run_mode(mode, root, reference, baseline_result=None):
    reader, adapter, cache_module, trajectory = module_bundle()
    numeric = trajectory.numeric
    original_verify = numeric.verify_candidate
    hashes_path = root / (mode + '-per-label-digests.bin')
    expected_file = (root / 'baseline-per-label-digests.bin').open('rb') if mode == 'candidate' else None
    counters = {'labels': 0}
    wall_start, cpu_start = time.monotonic(), time.process_time()
    try:
        with hashes_path.open('xb') as hashes:
            def verify_and_record(record, context, config, witness):
                result = original_verify(record, context, config, witness)
                counters['labels'] += 1
                material = {'ordinal': counters['labels'], 'component': record['component'],
                            'before': record['probe_witness']['before_sha256'],
                            'after': record['probe_witness']['after_sha256'], 'result': result}
                digest = hashlib.sha256(numeric.canonical(material)).digest()
                if expected_file is not None:
                    assert expected_file.read(32) == digest, ('label_result_differs', counters['labels'])
                hashes.write(digest)
                if counters['labels'] % 2000 == 0:
                    print(json.dumps({'mode': mode, 'labels_checked': counters['labels'],
                                      'elapsed_seconds': time.monotonic() - wall_start}), flush=True)
                return result
            numeric.verify_candidate = verify_and_record
            scoped = cache_module.installed(numeric, max_entries=2, max_key_bytes=4*1024**2) if mode == 'candidate' else nullcontext(None)
            with scoped as snap_cache:
                with adapter.bind_compact_sqlite(DB, DB_SHA, [(trajectory, PINS[TRAJECTORY])]) as transport:
                    result = trajectory.verify_database(DB, DB_SHA,
                        progress=lambda x: print(json.dumps({'mode': mode, 'progress': x}), flush=True))
                    assert transport.open_count == 1
                cache_stats = snap_cache.stats() if snap_cache is not None else None
            numeric.verify_candidate = original_verify
            assert counters['labels'] == result['labels'] == 26352 and result['events'] == 40
            assert without_timing_and_physical_identity(result) == without_timing_and_physical_identity(reference)
            assert math.isfinite(result['max_abs_error'])
            if baseline_result is not None:
                assert {k:v for k,v in result.items() if k != 'elapsed_seconds'} == {k:v for k,v in baseline_result.items() if k != 'elapsed_seconds'}
                assert expected_file.read(1) == b''
            hashes.flush()
            os.fsync(hashes.fileno())
    finally:
        numeric.verify_candidate = original_verify
        if expected_file is not None:
            expected_file.close()
    assert sha(DB) == DB_SHA
    result_report = {'mode': mode, 'frozen_result': result, 'labels_digest_sha256': sha(hashes_path),
                     'labels_digest_bytes': hashes_path.stat().st_size,
                     'wall_seconds': time.monotonic() - wall_start,
                     'cpu_seconds': time.process_time() - cpu_start,
                     'cache': cache_stats}
    write_json(root / (mode + '-result.json'), result_report)
    print(json.dumps({'mode': mode, 'finished': True, 'wall_seconds': result_report['wall_seconds'],
                      'labels': counters['labels'], 'cache': cache_stats}), flush=True)
    return result_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    gate = preflight()
    if args.preflight:
        assert args.output is None
        print(json.dumps(gate), flush=True)
        return
    assert args.output is not None and args.output.is_absolute()
    assert not any(p.is_symlink() for p in (args.output, *args.output.parents))
    args.output.mkdir(exist_ok=False)
    write_json(args.output / 'preflight.json', gate)
    try:
        ref = source_checks()
        a = run_mode('baseline', args.output, ref)
        b = run_mode('candidate', args.output, ref, a['frozen_result'])
        assert a['labels_digest_sha256'] == b['labels_digest_sha256']
        report = {'at': datetime.datetime.now().astimezone().isoformat(),
                  'kind': 'full_0078_one_oracle_frozen_trajectory_comparison_not_full_six',
                  'input_database_sha256': DB_SHA, 'original_database_sha256': RAW_SHA,
                  'entry_sha256': sha(Path(__file__)), 'source_report_sha256': PINS[REF],
                  'events': 40, 'labels': 26352, 'per_label_frozen_return_digests_all_equal': True,
                  'same_machine_process_and_transport': True, 'baseline_runs_before_candidate': True,
                  'baseline': a, 'candidate': b,
                  'timing_scope': 'complete trajectory check on Mac; sequential order and OS cache may bias timings; not a formal resource benchmark',
                  'full_six_oracle_acceptance': False, 'candidate_installed_in_production': False,
                  'existing_0030_0037_or_A100_modified': False}
        write_json(args.output / 'full-trajectory-comparison.json', report)
        print(json.dumps({'complete': True, 'path': str(args.output / 'full-trajectory-comparison.json'),
                          'sha256': sha(args.output / 'full-trajectory-comparison.json')}), flush=True)
    except BaseException as exc:
        write_json(args.output / 'failure.json', {'kind': 'comparison_failed_preserved',
                   'error': repr(exc), 'traceback': traceback.format_exc(),
                   'no_automatic_retry': True, 'original_data_preserved': True})
        raise


if __name__ == '__main__':
    main()
