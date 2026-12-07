"""Exercise the frozen trajectory oracle and snapshot cache on synthetic data."""
from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import time
import zlib

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
FIXTURES = BASE / 'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002'
OUT = HERE / 'synthetic-snapshot-cache-controls.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def rejected(fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError, TypeError, OverflowError):
        return True
    raise AssertionError('invalid synthetic control was accepted')


def main():
    assert not OUT.exists() and sha(SOURCE) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    trajectory = module('synthetic_frozen_trajectory', SOURCE)
    candidate = module('synthetic_snapshot_cache_candidate', HERE / 'snapshot_cache.py')
    numeric, original = trajectory.numeric, trajectory.numeric.snapshot
    assert sha(Path(numeric.__file__)) == '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
    matrix = json.loads((FIXTURES / 'witness-matrix.json').read_bytes())
    acceptance = json.loads((FIXTURES / 'acceptance.json').read_bytes())
    cases, negatives = [], []
    for item in matrix['cases']:
        source = FIXTURES / 'unpack/case-databases' / item['database']['path']
        digest = sha(source)
        assert digest == item['database']['sha256'] and source.stat().st_size == item['database']['bytes']
        started = time.monotonic()
        baseline = trajectory.verify_database(source, digest)
        baseline_wall = time.monotonic() - started
        started = time.monotonic()
        with candidate.installed(numeric) as cache:
            optimized = trajectory.verify_database(source, digest)
            stats = cache.stats()
        optimized_wall = time.monotonic() - started
        assert numeric.snapshot is original and sha(source) == digest
        baseline.pop('elapsed_seconds'); optimized.pop('elapsed_seconds')
        assert baseline == optimized and stats['misses'] > 0 and stats['hits'] > 0
        cases.append({'key': item['key'], 'events': baseline['events'], 'labels': baseline['labels'],
                      'result_exact_except_elapsed': True, 'baseline_seconds': baseline_wall,
                      'candidate_seconds': optimized_wall, 'snapshot_cache': stats})
    for item in acceptance['malformed_controls_refused']:
        source = FIXTURES / 'mutations' / (item['control'] + '.sqlite')
        digest = sha(source)
        assert digest == item['database_sha256']
        rejected(lambda: trajectory.verify_database(source, digest))
        with candidate.installed(numeric):
            rejected(lambda: trajectory.verify_database(source, digest))
        assert numeric.snapshot is original and sha(source) == digest
        negatives.append(item['control'])

    source = FIXTURES / 'unpack/case-databases' / matrix['cases'][0]['database']['path']
    db = sqlite3.connect(source.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        values = []
        for payload, in db.execute('SELECT payload FROM priority_probe_witnesses'):
            v = json.loads(zlib.decompress(payload))
            if v.get('kind') == 'exclusive_raw_kernel_search_snapshot_v1':
                try:
                    original(v)
                except (AssertionError, ValueError, KeyError):
                    continue
                if all(numeric.canonical(v) != numeric.canonical(prior) for prior in values):
                    values.append(v)
                if len(values) == 2:
                    break
        assert len(values) == 2
    finally:
        db.close()
    value = values[0]
    baseline_tree = original(value)
    with candidate.installed(numeric) as cache:
        first = numeric.snapshot(value)
        reordered = dict(reversed(list(value.items())))
        second = numeric.snapshot(reordered)
        assert first is second and cache.stats()['hits'] == 1
        assert dict(first.p) == baseline_tree.p and dict(first.weights) == baseline_tree.weights
        assert dict(first.allowed) == baseline_tree.allowed and dict(first.enter) == baseline_tree.enter
        assert dict(first.exit) == baseline_tree.exit and list(first.row_lse) == baseline_tree.row_lse
        assert list(first.slots) == baseline_tree.slots and list(first.factors) == baseline_tree.factors
        assert first.cut(value['active'], value['frontier'], value['nodes']) == baseline_tree.cut(value['active'], value['frontier'], value['nodes'])
        for h, row in baseline_tree.p.items():
            assert first.ancestor(0, h) == baseline_tree.ancestor(0, h)
            assert first.upper(h, value['nodes']) == baseline_tree.upper(h, value['nodes'])
            assert first.p[h] == row
        assert numeric.mass(value, first) == numeric.mass(value, baseline_tree)
        try:
            first.p[0] = ()
        except TypeError:
            pass
        else:
            raise AssertionError('cached prefix mapping is mutable')
        try:
            first.p = {}
        except AttributeError:
            pass
        else:
            raise AssertionError('cached snapshot attributes are mutable')
        bad = copy.deepcopy(value)
        bad['prefixes'][0][7] = '0' * 64
        before_hits = cache.stats()['hits']
        rejected(lambda: numeric.snapshot(bad))
        assert cache.stats()['hits'] == before_hits
        non_json = copy.deepcopy(value)
        non_json['active'] = tuple(non_json['active'])
        rejected(lambda: numeric.snapshot(non_json))
    assert numeric.snapshot is original
    with candidate.installed(numeric, max_entries=1) as cache:
        numeric.snapshot(values[0]); numeric.snapshot(values[1]); numeric.snapshot(values[0])
        assert cache.stats()['misses'] == 3 and cache.stats()['evictions'] == 2
    with candidate.installed(numeric, max_key_bytes=1) as cache:
        numeric.snapshot(values[0]); numeric.snapshot(values[0])
        assert cache.stats()['bypasses'] == 2 and cache.stats()['hits'] == 0
    try:
        with candidate.installed(numeric):
            raise RuntimeError('synthetic context failure')
    except RuntimeError:
        pass
    assert numeric.snapshot is original
    assert len(cases) == 3 and len(negatives) == 5 and sha(SOURCE) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    report = {'at': datetime.datetime.now().astimezone().isoformat(), 'scope': 'synthetic fixtures only',
              'candidate_sha256': sha(HERE / 'snapshot_cache.py'), 'original_trajectory_sha256': sha(SOURCE),
              'original_numeric_sha256': sha(Path(numeric.__file__)), 'cases': cases,
              'original_and_candidate_reject_mutations': negatives,
              'extra_controls': ['exact canonical equality hit', 'tree data and arithmetic equality',
                                 'immutable tree view', 'mutated input does not hit', 'non-JSON rejected',
                                 'bounded eviction', 'oversize bypass', 'restoration after exception'],
              'complete_fixture_results_equal_except_elapsed': True,
              'real0030_or_0037_executed': False, 'production_code_modified': False,
              'actual112_timing_or_memory_not_measured': True, 'scientific_acceptance': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'fixtures': len(cases),
                      'mutations_rejected': len(negatives), 'hits': sum(c['snapshot_cache']['hits'] for c in cases),
                      'real_sequences_executed': False}))


if __name__ == '__main__':
    main()
