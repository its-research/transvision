"""Profile unchanged frozen checks on the five already chosen real labels.

No replay or model execution. Sampling and profiler overhead prevent treating
these numbers as full-trajectory timings or a formal resource measurement.
"""
from contextlib import nullcontext
from pathlib import Path
import cProfile
import datetime
import hashlib
import importlib.util
import json
import pstats
import sqlite3
import time

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'compare_real0078_five_label_samples.py'
SAMPLES = HERE / 'real0078-five-label-sample-comparison.json'
OUT = HERE / 'same-five-original-labels-cold-cache-profile.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(ORIGINAL) == '351f845637a28de97b1fb2efa91c3894af2bc0291d4d4f6a960d82f56e7fc875'
    assert sha(SAMPLES) == 'e7030fcf6afccf73ac6473bc3dce2860d6c87e2623943beb4bd6a357ebc5e754'
    spec = importlib.util.spec_from_file_location('existing_five_label_inputs', ORIGINAL)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    original = json.loads(SAMPLES.read_bytes())
    assert sha(cfg.DB) == original['database_sha256']
    assert sha(cfg.TRAJECTORY) == original['frozen_trajectory_sha256']
    assert sha(cfg.READER) == original['compact_reader_sha256']
    assert sha(cfg.CACHE) == original['candidate_sha256']
    numeric = cfg.load('fixed_profile_frozen_trajectory', cfg.TRAJECTORY).numeric
    reader = cfg.load('fixed_profile_compact_reader', cfg.READER)
    cache = cfg.load('fixed_profile_snapshot_candidate', cfg.CACHE)
    assert sha(Path(numeric.__file__)) == original['frozen_numeric_sha256']
    assert numeric.ATOL == numeric.RTOL == 1e-8
    loaded = []
    db = sqlite3.connect(cfg.DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        for sample in original['samples']:
            audit = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=?', (sample['event_ordinal'],)).fetchone()[0])
            selection = audit['allocation_trace'][0]
            training = selection['allocation_training']
            record = next(r for r in training['candidates'] if r['component'] == selection['component'])
            assert record['component'] == sample['component']
            keys = [record['probe_witness'][k] for k in ('before_sha256', 'after_sha256')]
            assert keys == sample['witness_sha256']
            payload = {key: reader.decode(db, key) for key in keys}
            assert all(hashlib.sha256(v).hexdigest() == k for k, v in payload.items())
            loaded.append((sample, record, training['causal_search_context'], payload))
    finally:
        db.close()
    results = []
    for mode in ('frozen', 'candidate_cold'):
        profiler = cProfile.Profile()
        per_sample = []
        for sample, record, context, payload in loaded:
            def witness(key):
                return json.loads(payload[key])
            scope = cache.installed(numeric, max_entries=2, max_key_bytes=4 * 1024**2) if mode == 'candidate_cold' else nullcontext(None)
            with scope as snapshot_cache:
                start, cpu = time.perf_counter(), time.process_time()
                profiler.enable()
                try:
                    value = numeric.verify_candidate(record, context, config, witness)
                finally:
                    profiler.disable()
                elapsed, used = time.perf_counter() - start, time.process_time() - cpu
                # The frozen return contains a tuple of witness SHA strings;
                # its preserved JSON report necessarily represents it as a list.
                # Compare the exact canonical JSON bytes, without a numeric
                # tolerance or dropping any value from the original result.
                assert numeric.canonical(value) == numeric.canonical(sample['frozen_result'])
                per_sample.append({'event': sample['event_ordinal'], 'wall_seconds_with_profiler': elapsed,
                                   'cpu_seconds_with_profiler': used, 'result_equal_to_original_sample': True,
                                   'cache': snapshot_cache.stats() if snapshot_cache is not None else None})
        stats = pstats.Stats(profiler)
        rows = []
        for (file, line, function), (primitive, total, own, cumulative, callers) in stats.stats.items():
            rows.append({'file': file, 'line': line, 'function': function,
                         'primitive_calls': primitive, 'total_calls': total,
                         'self_seconds': own, 'cumulative_seconds': cumulative})
        rows.sort(key=lambda r: r['cumulative_seconds'], reverse=True)
        results.append({'mode': mode, 'samples': per_sample, 'profiler_total_seconds': stats.total_tt,
                        'top30_cumulative_functions': rows[:30],
                        'top30_self_functions': sorted(rows, key=lambda r: r['self_seconds'], reverse=True)[:30]})
    assert sha(cfg.DB) == original['database_sha256']
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'entry_sha256': sha(Path(__file__)),
              'sample_source': str(SAMPLES), 'sample_source_sha256': sha(SAMPLES),
              'database_sha256': original['database_sha256'],
              'same_five_previously_selected_original_labels': True,
              'ten_results_match_original_frozen_sample_values': True,
              'original_semantic_ATOL_RTOL': [1e-8, 1e-8], 'results': results,
              'scope': 'Five fixed stored labels; each candidate call begins cold. Witness JSON parse included, initial DB read/decompression and source-hook setup excluded. cProfile adds overhead; cumulative times overlap and must not be summed.',
              'complete_trajectory_or_e2e_profile': False, 'formal_resource_benchmark': False,
              'optimization_deployed_or_existing_tasks_changed': False}
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT),
                      'hotspots': [{'mode': r['mode'], 'profile_seconds': r['profiler_total_seconds'],
                                    'top': r['top30_cumulative_functions'][:8]} for r in results]}))


if __name__ == '__main__':
    main()
