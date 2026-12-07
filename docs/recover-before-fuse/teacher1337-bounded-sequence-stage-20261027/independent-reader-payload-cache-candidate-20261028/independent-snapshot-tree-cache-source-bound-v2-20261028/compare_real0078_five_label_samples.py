"""Compare frozen independent candidate-label checks on five sealed 0078 labels.

This reads selected original witness bytes into memory on the Mac, then calls
the unchanged frozen label oracle. It is not an event replay, an end-to-end
benchmark, or a replacement for full sequence acceptance.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import sqlite3
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027'
DB = BASE / 'teacher1337-original0078-source-bound-lossless-storage-20261028T0752/sequence0078.compact.sqlite'
TRAJECTORY = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
READER = HERE.parent / 'candidate_reader.py'
CACHE = HERE / 'snapshot_cache.py'
JOIN = DOC / 'original1337-seven-targets-seven-factors-current-source-join-20261028.json'
OUT = HERE / 'real0078-five-label-sample-comparison.json'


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


def timed(fn, repeat):
    rows = []
    value = None
    for _ in range(repeat):
        start, cpu = time.perf_counter(), time.process_time()
        value = fn()
        rows.append({'wall_seconds': time.perf_counter() - start,
                     'CPU_seconds': time.process_time() - cpu})
    return value, rows


def main():
    assert not OUT.exists() and not any(p.is_symlink() for p in (DB, *DB.parents))
    assert not any(Path(str(DB) + suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
    assert sha(DB) == '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
    assert sha(TRAJECTORY) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    assert sha(READER) == '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
    assert sha(CACHE) == 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    assert sha(JOIN) == 'cef95def8d0de952e623752fb007ae6579982fa57c0ce9ff9087b1c7d254d141'
    row = next(x for x in json.loads(JOIN.read_bytes())['rows'] if x['sequence'] == '0078')
    assert row['scoped_target_report_joined'] and row['factor_parity_accepted']
    assert sha(Path(row['report'])) == row['report_SHA'] and sha(Path(row['audit'])) == row['audit_SHA']
    numeric = load('label_sample_frozen_trajectory', TRAJECTORY).numeric
    reader = load('label_sample_frozen_reader', READER)
    cache_module = load('label_sample_snapshot_cache', CACHE)
    original = numeric.snapshot
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        samples = []
        for ordinal in (0, 10, 20, 30, 39):
            audit = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()[0])
            selection = audit['allocation_trace'][0]
            training = selection['allocation_training']
            matches = [r for r in training['candidates'] if r['component'] == selection['component']]
            assert len(matches) == 1
            record = matches[0]
            witness_keys = [record['probe_witness'][key] for key in ('before_sha256', 'after_sha256')]
            witness_bytes = {key: reader.decode(db, key) for key in witness_keys}
            assert all(hashlib.sha256(value).hexdigest() == key for key, value in witness_bytes.items())
            def witness(key):
                assert key in witness_bytes
                return json.loads(witness_bytes[key])
            def check():
                return numeric.verify_candidate(record, training['causal_search_context'], config, witness)
            baseline, baseline_timing = timed(check, 3)
            with cache_module.installed(numeric, max_entries=2) as cache:
                cold, cold_timing = timed(check, 1)
                warm, warm_timing = timed(check, 3)
                assert baseline == cold == warm
                stats = cache.stats()
                assert stats['hits'] >= 5
            assert numeric.snapshot is original
            samples.append({'event_ordinal': ordinal, 'component': record['component'],
                            'operation_kind': record['operation']['kind'], 'witness_sha256': witness_keys,
                            'witness_bytes': [len(witness_bytes[key]) for key in witness_keys],
                            'identical_original_and_candidate_result': True, 'frozen_result': baseline,
                            'baseline_runs': baseline_timing, 'candidate_cold_run': cold_timing[0],
                            'candidate_repeated_runs': warm_timing,
                            'baseline_median_wall': statistics.median(x['wall_seconds'] for x in baseline_timing),
                            'candidate_repeated_median_wall': statistics.median(x['wall_seconds'] for x in warm_timing),
                            'candidate_cache_stats': stats})
    finally:
        db.close()
    assert sha(DB) == '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
    assert sha(CACHE) == 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'scope': 'five stored 0078 candidate labels at original events 0,10,20,30,39',
              'python': sys.version, 'sequence': '0078', 'database_sha256': sha(DB),
              'frozen_trajectory_sha256': sha(TRAJECTORY), 'frozen_numeric_sha256': sha(Path(numeric.__file__)),
              'compact_reader_sha256': sha(READER), 'candidate_sha256': sha(CACHE),
              'qualified_raw_case_join_sha256': sha(JOIN), 'semantic_ATOL_RTOL': [1e-8, 1e-8],
              'samples': samples, 'all_sample_results_exact': True,
              'timing_scope': 'same five labels repeatedly; witness JSON parsing included; database IO and full trajectory excluded',
              'whole_sequence_recomputed': False, 'end_to_end_performance_measured': False,
              'formal_resource_comparison': False, 'compact_numeric_acceptance_not_inherited': True,
              '0030_0037_A100_or_teacher_modified': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'labels': len(samples),
                      'medians': [{'ordinal': x['event_ordinal'], 'baseline': x['baseline_median_wall'],
                                   'candidate_hit': x['candidate_repeated_median_wall']} for x in samples]}))


if __name__ == '__main__':
    main()
