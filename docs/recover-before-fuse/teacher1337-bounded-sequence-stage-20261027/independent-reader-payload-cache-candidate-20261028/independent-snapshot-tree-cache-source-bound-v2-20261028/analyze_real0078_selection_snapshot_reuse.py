"""Analyze real witness-reference reuse without replaying the teacher or any event.

Within each stored allocation selection the frozen verifier calls the before and
after snapshots of every candidate, then the chosen after-snapshot. Resetting a
simulated cache at each selection intentionally excludes calls at event boundaries
and any reuse carried between selections; this is not a runtime measurement.
"""
from collections import OrderedDict
import ast
import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027'
DB = BASE / 'teacher1337-original0078-source-bound-lossless-storage-20261028T0752/sequence0078.compact.sqlite'
TRAJECTORY = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
NUMERIC = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py'
JOIN = DOC / 'original1337-seven-targets-seven-factors-current-source-join-20261028.json'
SAMPLE = HERE / 'real0078-five-snapshot-sample-comparison.json'
OUT = HERE / 'real0078-selection-snapshot-cache-access-analysis.json'
CAP = 4 * 1024**2


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert not OUT.exists() and not any(p.is_symlink() for p in (DB, *DB.parents))
    assert not any(Path(str(DB) + suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
    assert sha(DB) == '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
    assert sha(TRAJECTORY) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    assert sha(NUMERIC) == '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
    assert sha(JOIN) == 'cef95def8d0de952e623752fb007ae6579982fa57c0ce9ff9087b1c7d254d141'
    assert sha(SAMPLE) == 'e1d5f436589943eff00fe7f0b968b8bbe92e48293dbc95bad96a270d04a7ab4e'
    tree = ast.parse(NUMERIC.read_text())
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'verify_candidate')
    calls = [x for x in ast.walk(function) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
             and x.func.id == 'snapshot']
    assert len(calls) == 2 and [ast.unparse(x.args[0]) for x in calls] == ['before', 'after']
    row = next(x for x in json.loads(JOIN.read_bytes())['rows'] if x['sequence'] == '0078')
    assert row['scoped_target_report_joined'] and row['factor_parity_accepted']
    assert sha(Path(row['report'])) == row['report_SHA'] and sha(Path(row['audit'])) == row['audit_SHA']
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        records = db.execute('SELECT sha,raw_bytes,substr(payload,1,6) FROM priority_probe_witnesses').fetchall()
        assert len(records) == 4455 and all(bytes(r[2]) == b'RBFW2\x00' for r in records)
        sizes = {key: size for key, size, _ in records}
        assert len(sizes) == len(records) and all(type(x) is int and x > 0 for x in sizes.values())
        totals = {'selections': 0, 'labels': 0, 'snapshot_calls_in_selection': 0,
                  'cold_reset_simulated_hits': 0, 'cold_reset_simulated_misses': 0,
                  'oversize_bypasses': 0, 'same_before_after_labels': 0,
                  'chosen_after_hits': 0, 'chosen_after_calls': 0}
        per_event = []
        for ordinal, audit_bytes in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
            assert ordinal == len(per_event)
            audit = json.loads(audit_bytes)
            this = {'ordinal': ordinal, 'labels': 0, 'selections': 0, 'calls': 0, 'hits': 0, 'oversize': 0}
            for selection in audit['allocation_trace']:
                training = selection['allocation_training']
                candidates = training['candidates']
                chosen = selection['component']
                matches = [x for x in candidates if x['component'] == chosen]
                assert len(matches) == 1
                accesses = []
                for record in candidates:
                    before = record['probe_witness']['before_sha256']
                    after = record['probe_witness']['after_sha256']
                    assert before in sizes and after in sizes
                    accesses.extend((('before', before), ('after', after)))
                    totals['same_before_after_labels'] += before == after
                accesses.append(('chosen_after', matches[0]['probe_witness']['after_sha256']))
                cache = OrderedDict()
                used = 0
                for kind, key in accesses:
                    size = sizes[key]
                    totals['snapshot_calls_in_selection'] += 1
                    this['calls'] += 1
                    if kind == 'chosen_after':
                        totals['chosen_after_calls'] += 1
                    if key in cache:
                        cache.move_to_end(key)
                        totals['cold_reset_simulated_hits'] += 1
                        this['hits'] += 1
                        if kind == 'chosen_after':
                            totals['chosen_after_hits'] += 1
                        continue
                    totals['cold_reset_simulated_misses'] += 1
                    if size > CAP:
                        totals['oversize_bypasses'] += 1
                        this['oversize'] += 1
                        continue
                    while cache and (len(cache) >= 2 or used + size > CAP):
                        _, removed = cache.popitem(last=False)
                        used -= removed
                    cache[key] = size
                    used += size
                totals['selections'] += 1
                totals['labels'] += len(candidates)
                this['selections'] += 1
                this['labels'] += len(candidates)
            assert this['labels'] == audit['priority_feature_rows']
            per_event.append(this)
    finally:
        db.close()
    assert len(per_event) == row['events'] == 40
    assert totals['labels'] == row['teacher_model_improvement_labels'] == 26352
    assert totals['snapshot_calls_in_selection'] == 2 * totals['labels'] + totals['selections']
    assert totals['cold_reset_simulated_hits'] + totals['cold_reset_simulated_misses'] == totals['snapshot_calls_in_selection']
    assert sha(DB) == '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'scope': 'reference-order simulation within each 0078 selection, cold reset per selection',
              'sequence': '0078', 'database_sha256': sha(DB), 'frozen_trajectory_sha256': sha(TRAJECTORY),
              'frozen_numeric_sha256': sha(NUMERIC), 'sample_comparison_sha256': sha(SAMPLE),
              'original_database_events': len(per_event), 'stored_witnesses': len(sizes),
              'witnesses_RBFW2_canonical_reconstruction': True,
              'max_witness_raw_bytes': max(sizes.values()),
              'witnesses_larger_than_cache_byte_cap': sum(x > CAP for x in sizes.values()),
              'cache_entries': 2, 'cache_total_key_bytes': CAP, 'totals': totals, 'per_event': per_event,
              'assumptions': ['A stored identical witness reference resolves to the same immutable canonical bytes.',
                              'All prior original audits and source hashes remain valid; no candidate computation was rerun.',
                              'Extra snapshot calls in initial/final component and merge paths are outside this simulation.',
                              'An empty cache is assumed at the start of every selection; real runtime does not reset it.'],
              'actual_cache_hits_or_time_measured': False, 'whole_sequence_rerun': False,
              'scientific_acceptance': False, '0030_0037_A100_and_teacher_modified': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), **totals}))


if __name__ == '__main__':
    main()
