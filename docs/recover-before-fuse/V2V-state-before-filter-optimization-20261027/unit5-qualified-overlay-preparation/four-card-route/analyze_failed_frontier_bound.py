"""Bound the failed unit's pre-allocation frontier without replaying events.

The numerical bound is a conditional code-and-committed-state inference, not
an observation of the rolled-back transaction's counters.
"""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
from pathlib import Path
import sqlite3


BASE = Path('/Volumes/Data/test/recover-before-fuse')
ROUTE = Path(__file__).resolve().parent
RUNTIME = ROUTE.parents[1] / 'full-unit4-retry-preparation/local-overlay-source-check-v1/runtime'
COLLECTION = BASE / 'V2V-unit5-four-card-complete-pipeline-20261028T0022/collection'
ANALYSIS = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350'
OUTPUT = ANALYSIS / 'preallocation-frontier-upper-bound-20261028.json'
SOURCE_NAMES = (
    'persistent_component_tracking.py', 'persistent_component_store.py',
    'persistent_forest.py', 'exclusive_completion_tracking.py',
    'covered_completion_tracking.py', 'completion_component_tracking.py',
    'persistent_cache_stream.py',
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def function(tree, class_name, function_name):
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == function_name)


def call_lines(node, name):
    return [n.lineno for n in ast.walk(node) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == name]


def main():
    assert not OUTPUT.exists()
    manifest_path = COLLECTION / 'actual-production-runtime-manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    all13 = json.loads((COLLECTION.parent / 'unit5-failed-all13-artifacts-final-SHA-readback.json').read_bytes())
    assert all13['production_status'] == 'failed' and all13['all13_registered_artifact_bytes_current_SHA_reread']
    assert sha(manifest_path) == all13['registered_artifacts']['actual-production-runtime-manifest']['sha256']
    sources = {}
    trees = {}
    for name in SOURCE_NAMES:
        relative = 'transvision/models/event_track_v2x/' + name
        source = RUNTIME / relative
        assert source.stat().st_size == manifest['sources'][relative]['bytes']
        digest = sha(source)
        assert digest == manifest['sources'][relative]['sha256']
        sources[name] = digest
        trees[name] = ast.parse(source.read_text())
    log = COLLECTION / 'complete-unit-log.json'
    assert sha(log) == all13['registered_artifacts']['complete-unit-log']['sha256']
    tail = log.read_text().splitlines()[-35:]
    assert any('persistent_component_tracking.py", line 308, in _component_inference' in line for line in tail)
    assert any('prefix_count, frontier_count = self._storage_counts()' in line for line in tail)
    assert any('shared component prefix/frontier capacity exhausted' in line for line in tail)

    tracking = trees['persistent_component_tracking.py']
    inference = function(tracking, 'PersistentComponentTracker', '_component_inference')
    for name in ('append_partition', 'activate_kernel', 'seed_complete_action', '_storage_counts'):
        assert len(call_lines(inference, name)) >= 1
    guard = min(call_lines(inference, '_storage_counts'))
    assert max(min(call_lines(inference, n)) for n in
               ('append_partition', 'activate_kernel', 'seed_complete_action')) < guard
    assert min(call_lines(inference, '_next_allocation_work')) > guard
    storage = function(tracking, 'PersistentComponentTracker', '_storage_counts')
    assert any(isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or) for n in ast.walk(storage))

    frozen = json.loads((ANALYSIS / 'failed-unit5-storage-readonly-analysis.json').read_bytes())
    database = ANALYSIS / 'original-committed-state.sqlite'
    assert sha(database) == frozen['extracted_DB_SHA'] == 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'
    assert frozen['failure_metadata']['completed_events'] == frozen['database_events'] == 272
    assert frozen['committed_prefixes_all_components'] == 970694
    db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        config = meta['config']
        limit = config['state']['active_limit']
        live = [component for component, in db.execute('SELECT component FROM component_catalog WHERE live=1')]
        assert len(live) == frozen['live_components'] == 39
        assert limit == 4 and config['max_components'] == 4096 and config['max_total_frontier'] == 65536
        active_total = frontier_total = 0
        for component in live:
            rows = {k: json.loads(v) for k, v in db.execute(
                f"SELECT k,v FROM pc{component}_meta WHERE k IN ('state','config')")}
            state, local_config = rows['state'], rows['config']
            active, frontier = state['active'], state['frontier']
            assert len(set(active)) == len(active) and len(set(frontier)) == len(frontier)
            assert len(active) <= limit == local_config['state']['active_limit']
            active_total += len(active)
            frontier_total += len(frontier)
        assert active_total == 41 and frontier_total == frozen['committed_live_frontier'] == 264
    finally:
        db.close()
    # Each old component's activation can add at most its old active count;
    # seeding then adds at most active_limit+1. A newly created component
    # starts with one frontier root, no active entries; activation and one
    # seed can leave at most three entries. The check in append_partition
    # permits at most max_components live components. Counting all of these
    # as new *as well as* all old ones is intentionally conservative.
    upper = frontier_total + active_total + len(live) * (limit + 1) + 3 * config['max_components']
    assert upper == 12788 and upper < config['max_total_frontier']
    assert sha(database) == frozen['extracted_DB_SHA']
    proof = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'analysis_kind': 'static_upper_bound_not_failed_transaction_counter_observation',
        'task_id': all13['task_id'], 'registered_log_sha256': sha(log),
        'runtime_manifest_sha256': sha(manifest_path), 'source_sha256': sources,
        'committed_database_sha256': sha(database), 'committed_events': 272,
        'committed_live_components': len(live), 'committed_live_frontier': frontier_total,
        'committed_live_active': active_total, 'active_limit': limit,
        'max_live_components': config['max_components'],
        'source_backed_bound_formula': '264 + 41 + 39*(4+1) + 3*4096',
        'preallocation_frontier_conservative_upper_bound': upper,
        'original_total_frontier_limit': config['max_total_frontier'],
        'committed_prefix_count': frozen['committed_prefixes_all_components'],
        'original_total_prefix_limit': config['max_total_prefix_nodes'],
        'conditional_inference': 'Under the frozen control flow and committed frontier/active state remaining faithful in memory, the logged pre-allocation guard can only be the global prefix branch; its failed-transaction prefix count was at least 1000001, a net increase of at least 29307 from the committed snapshot.',
        'assumptions_and_limits': [
            'This is a conservative source-and-committed-state bound, not a saved in-memory guard counter.',
            'The inference assumes no unobserved in-memory corruption or external mutation between the last commit and the failed guard.',
            'It does not identify which component or which fallback created the excess prefixes.',
            'The next event was not replayed, and exact failed-transaction state and input remain unobserved.',
        ],
        'no_failed_event_replayed': True, 'no_budget_or_tolerance_modified': True,
        'original_source_and_failed_artifacts_preserved': True, 'scientific_acceptance': False,
    }
    with OUTPUT.open('x') as destination:
        json.dump(proof, destination, indent=2, ensure_ascii=False)
        destination.write('\n')
    print(json.dumps({'output': str(OUTPUT), 'sha256': sha(OUTPUT),
                      'frontier_upper_bound': upper, 'frontier_limit': config['max_total_frontier'],
                      'minimum_net_prefix_increase_if_frozen_state_assumptions_hold': 29307,
                      'no_replay': True}))


if __name__ == '__main__':
    main()
