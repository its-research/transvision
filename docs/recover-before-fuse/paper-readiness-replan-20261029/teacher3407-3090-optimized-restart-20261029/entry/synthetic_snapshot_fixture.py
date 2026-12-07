"""Benchmark a synthetic snapshot; never execute a real teacher sequence."""
from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
OUT = HERE / 'large-synthetic-snapshot-performance-controls.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def synthetic_snapshot(numeric, n):
    seq = 'synthetic-no-real-sequence'
    rows = [[0, None, 0, None, None, None, '[]', numeric.tree_module.digest(['persistent-forest-root', seq])]]
    for i in range(n):
        parent = i
        jumps = [parent]
        bit = 0
        while bit < len(json.loads(rows[jumps[-1]][6])):
            jumps.append(json.loads(rows[jumps[-1]][6])[bit])
            bit += 1
        digest = numeric.tree_module.digest([rows[parent][7], i, -1, i])
        rows.append([i + 1, parent, i + 1, -1, i, None, json.dumps(jumps, separators=(',', ':')), digest])
    return {'kind': 'exclusive_raw_kernel_search_snapshot_v1', 'sequence_id': seq,
            'nodes': n, 'revision': 0, 'slots': [[0, 'frame-' + str(i)] for i in range(n)],
            'factors': [[[-1, 0.0]] for _ in range(n)], 'prefixes': rows,
            'prefix_count': len(rows), 'active': [n], 'frontier': []}


def tree_digest(tree):
    value = {'prefixes': [list(tree.p[h]) for h in sorted(tree.p)],
             'weights': [[h, tree.weights[h]] for h in sorted(tree.weights)],
             'allowed': [[h, list(tree.allowed[h])] for h in sorted(tree.allowed)],
             'enter': [[h, tree.enter[h]] for h in sorted(tree.enter)],
             'exit': [[h, tree.exit[h]] for h in sorted(tree.exit)],
             'row_lse': list(tree.row_lse)}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def main():
    assert not OUT.exists() and sha(SOURCE) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    trajectory = module('large_synthetic_frozen_trajectory', SOURCE)
    candidate = module('large_synthetic_snapshot_cache', HERE / 'snapshot_cache.py')
    numeric, original = trajectory.numeric, trajectory.numeric.snapshot
    value = synthetic_snapshot(numeric, 2000)
    repeats = 10
    started, cpu = time.monotonic(), time.process_time()
    for _ in range(repeats):
        baseline = original(value)
    baseline_wall, baseline_cpu = time.monotonic() - started, time.process_time() - cpu
    baseline_digest = tree_digest(baseline)
    baseline_mass = numeric.mass(value, baseline)
    started, cpu = time.monotonic(), time.process_time()
    with candidate.installed(numeric) as cache:
        for _ in range(repeats):
            result = numeric.snapshot(value)
        cached_wall, cached_cpu = time.monotonic() - started, time.process_time() - cpu
        assert tree_digest(result) == baseline_digest and numeric.mass(value, result) == baseline_mass
        assert result.cut(value['active'], value['frontier'], value['nodes']) == baseline.cut(value['active'], value['frontier'], value['nodes'])
        assert cache.stats()['misses'] == 1 and cache.stats()['hits'] == repeats - 1
        corrupted = copy.deepcopy(value)
        corrupted['slots'][-1][0] = -1
        before = cache.stats()['hits']
        try:
            numeric.snapshot(corrupted)
        except (AssertionError, ValueError, TypeError):
            pass
        else:
            raise AssertionError('modified synthetic snapshot bypassed validation')
        assert cache.stats()['hits'] == before
        stats = cache.stats()
    assert numeric.snapshot is original
    report = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'synthetic single-path snapshot only; not real sequence or end-to-end runtime',
        'candidate_sha256': sha(HERE / 'snapshot_cache.py'), 'trajectory_sha256': sha(SOURCE),
        'synthetic_nodes': value['nodes'], 'synthetic_prefixes': value['prefix_count'],
        'repeated_snapshot_calls': repeats, 'baseline_wall_seconds': baseline_wall,
        'baseline_cpu_seconds': baseline_cpu, 'candidate_wall_seconds': cached_wall,
        'candidate_cpu_seconds': cached_cpu, 'candidate_snapshot_stats_after_negative': stats,
        'canonical_tree_digest': baseline_digest, 'tree_fields_mass_and_cut_exactly_equal': True,
        'corrupted_snapshot_rejected_without_cache_hit': True,
        'real0030_or_0037_executed': False, 'production_or_running_tasks_modified': False,
        'real_sequence_performance_and_memory_unmeasured': True, 'scientific_acceptance': False,
    }
    with OUT.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'nodes': value['nodes'],
                      'baseline_seconds': baseline_wall, 'candidate_seconds': cached_wall,
                      'result_exact': True, 'real_sequence_executed': False}))


if __name__ == '__main__':
    main()
