"""Compare frozen and cached snapshot implementations on five real sealed witnesses.

This local read-only sample is not a sequence replay, a full numeric acceptance,
or a same-resource experiment. It never contacts 112, A100, or teacher tasks.
"""
from pathlib import Path
import copy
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
STORAGE = DOC / 'original0078-lossless-storage-independent-final-readback-20261028.json'
JOIN = DOC / 'original1337-seven-targets-seven-factors-current-source-join-20261028.json'
TRAJECTORY = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
READER = HERE.parent / 'candidate_reader.py'
CACHE = HERE / 'snapshot_cache.py'
OUT = HERE / 'real0078-five-snapshot-sample-comparison.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def times(fn, repeats):
    result = []
    for _ in range(repeats):
        wall, cpu = time.perf_counter(), time.process_time()
        fn()
        result.append({'wall_seconds': time.perf_counter() - wall,
                       'CPU_seconds': time.process_time() - cpu})
    return result


def rejected(fn):
    try:
        fn()
    except (AssertionError, ValueError, TypeError, KeyError):
        return
    raise AssertionError('corrupted real snapshot was accepted')


def main():
    assert not OUT.exists()
    assert not any(p.is_symlink() for p in (DB, *DB.parents))
    assert not any(Path(str(DB) + suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
    index_path = DOC / 'original-six-source-qualified-cases-lossless-storage-index-20261028.json'
    assert sha(index_path) == '2c169d383ba004861059216f70c93ba21d470cb939d2f25d45cd724a59e00df5'
    index = json.loads(index_path.read_bytes())
    storage_row = next(x for x in index['cases'] if x['sequence'] == '0078')
    assert storage_row['proof'] == str(STORAGE) and storage_row['sha256'] == sha(STORAGE)
    s = json.loads(STORAGE.read_bytes())
    assert s['sequence'] == '0078' and s['all_original_witness_bytes_independently_equal']
    assert DB.stat().st_size == s['compact_SQLite_bytes'] and sha(DB) == s['compact_sha256']
    assert sha(JOIN) == 'cef95def8d0de952e623752fb007ae6579982fa57c0ce9ff9087b1c7d254d141'
    joined = json.loads(JOIN.read_bytes())
    row = next(x for x in joined['rows'] if x['sequence'] == '0078')
    assert row['scoped_target_report_joined'] and row['factor_parity_accepted']
    assert sha(Path(row['report'])) == row['report_SHA'] and sha(Path(row['audit'])) == row['audit_SHA']
    assert sha(TRAJECTORY) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    assert sha(READER) == '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
    assert sha(CACHE) == 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    trajectory = load('real_sample_frozen_trajectory', TRAJECTORY)
    reader = load('real_sample_compact_reader', READER)
    candidate = load('real_sample_snapshot_cache', CACHE)
    numeric, original = trajectory.numeric, trajectory.numeric.snapshot
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        assert db.execute('SELECT count(*) FROM priority_probe_witnesses').fetchone()[0] == s['witnesses'] == 4455
        samples = []
        for rowid in (1, 1114, 2227, 3341, 4455):
            key, = db.execute('SELECT sha FROM priority_probe_witnesses WHERE rowid=?', (rowid,)).fetchone()
            raw = reader.decode(db, key)
            assert hashlib.sha256(raw).hexdigest() == key
            value = json.loads(raw)
            assert value['kind'] == 'exclusive_raw_kernel_search_snapshot_v1'
            baseline = original(value)
            baseline_mass = numeric.mass(value, baseline)
            baseline_cut = baseline.cut(value['active'], value['frontier'], value['nodes'])
            baseline_times = times(lambda: original(value), 3)
            with candidate.installed(numeric, max_entries=1) as cache:
                start, cpu = time.perf_counter(), time.process_time()
                cached = numeric.snapshot(value)
                cold = {'wall_seconds': time.perf_counter() - start, 'CPU_seconds': time.process_time() - cpu}
                hot_times = times(lambda: numeric.snapshot(value), 3)
                assert numeric.snapshot(value) is cached
                assert dict(cached.p) == baseline.p and dict(cached.weights) == baseline.weights
                assert dict(cached.allowed) == baseline.allowed
                assert dict(cached.enter) == baseline.enter and dict(cached.exit) == baseline.exit
                assert dict(cached.children) == {key: tuple(values) for key, values in baseline.children.items()}
                assert list(cached.slots) == baseline.slots and list(cached.factors) == baseline.factors
                assert list(cached.row_lse) == baseline.row_lse
                assert numeric.mass(value, cached) == baseline_mass
                assert cached.cut(value['active'], value['frontier'], value['nodes']) == baseline_cut
                handles = sorted(set(value['active'] + value['frontier'][:5]))
                for handle in handles:
                    assert cached.ancestor(0, handle) == baseline.ancestor(0, handle)
                    assert cached.upper(handle, value['nodes']) == baseline.upper(handle, value['nodes'])
                    assert numeric.path_choices(cached, handle) == numeric.path_choices(baseline, handle)
                invalid = copy.deepcopy(value)
                invalid['prefixes'][0][7] = '0' * 64
                hits = cache.stats()['hits']
                rejected(lambda: original(invalid))
                rejected(lambda: numeric.snapshot(invalid))
                assert cache.stats()['hits'] == hits
                stats = cache.stats()
            assert numeric.snapshot is original
            samples.append({'rowid': rowid, 'witness_sha256': key, 'raw_bytes': len(raw),
                            'nodes': value['nodes'], 'prefix_count': value['prefix_count'],
                            'frontier_count': len(value['frontier']), 'same_tree_mass_cut_and_sampled_paths': True,
                            'corrupted_witness_rejected_by_both': True, 'baseline_recompute': baseline_times,
                            'candidate_cold': cold, 'candidate_repeated_hit': hot_times,
                            'baseline_median_wall': statistics.median(x['wall_seconds'] for x in baseline_times),
                            'candidate_hit_median_wall': statistics.median(x['wall_seconds'] for x in hot_times),
                            'cache_stats_after_rejection': stats})
    finally:
        db.close()
    assert sha(DB) == s['compact_sha256'] and sha(CACHE) == 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'scope': 'five evenly spaced real0078 sealed witnesses; repeated same-snapshot microbenchmark',
              'python': sys.version, 'sequence': '0078', 'DB': str(DB), 'DB_sha256': sha(DB),
              'storage_proof_sha256': sha(STORAGE), 'qualified_raw_case_join_sha256': sha(JOIN),
              'frozen_trajectory_sha256': sha(TRAJECTORY), 'reader_sha256': sha(READER),
              'candidate_sha256': sha(CACHE), 'semantic_ATOL_RTOL': [1e-8, 1e-8],
              'samples': samples, 'all_sample_results_exact': True,
              'whole_sequence_recomputed': False, 'end_to_end_performance_measured': False,
              'compact_numeric_acceptance_not_inherited': True, 'formal_resource_comparison': False,
              '0030_0037_A100_or_teacher_modified': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'samples': len(samples),
                      'medians': [{'rowid': x['rowid'], 'baseline': x['baseline_median_wall'],
                                   'candidate_hit': x['candidate_hit_median_wall']} for x in samples]}))


if __name__ == '__main__':
    main()
