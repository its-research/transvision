"""Bound the component merge implicated by the preserved unit5 failure.

This reads the committed database and source evidence only. It does not replay
the failed event or claim to have observed its rolled-back in-memory state.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

BASE = Path('/Volumes/Data/test/recover-before-fuse')
HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / 'full-unit4-retry-preparation/local-overlay-source-check-v1/runtime'
RESULTS = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350'
OUTPUT = RESULTS / 'preallocation-large-component-merge-bound-20261028.json'
COLLECT = BASE / 'V2V-unit5-four-card-complete-pipeline-20261028T0022/collection'
PREVIOUS_SHA = '1e0268b83f857a30dd0449ce8b470d987770d4b63b8c8a8f4530c4d568d28345'
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUTPUT.exists()
    prior = RESULTS / 'preallocation-frontier-upper-bound-20261028.json'
    assert sha(prior) == PREVIOUS_SHA
    previous = json.loads(prior.read_bytes())
    assert previous['preallocation_frontier_conservative_upper_bound'] < previous['original_total_frontier_limit']
    assert previous['committed_events'] == 272 and previous['no_failed_event_replayed']
    manifest = json.loads((COLLECT / 'actual-production-runtime-manifest.json').read_bytes())
    sources = {}
    for name, expected in previous['source_sha256'].items():
        relative = 'transvision/models/event_track_v2x/' + name
        source = RUNTIME / relative
        assert sha(source) == expected == manifest['sources'][relative]['sha256']
        sources[name] = expected
    database = RESULTS / 'original-committed-state.sqlite'
    assert sha(database) == DB_SHA
    db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        config = meta['config']
        rows = [(int(c), int(n)) for c, n in db.execute('''
            SELECT c.component, count(m.global_i) FROM component_catalog c
            JOIN component_members m ON m.component=c.component
            WHERE c.live=1 GROUP BY c.component ORDER BY c.component''')]
        assert len(rows) == 39 and len({c for c, _ in rows}) == 39
        assert sum(n for _, n in rows) == meta['state']['n'] == 34620
        giant = dict(rows)[258]
        assert giant == 34356 and max(rows, key=lambda row: row[1])[0] == 258
        assert config['max_new_observations'] == 256
        assert config['max_total_prefix_nodes'] == 1000000
        max_new = config['max_new_observations']
        old_other = sum(n for c, n in rows if c != 258)
        assert old_other == 264
        minimum_net_growth = config['max_total_prefix_nodes'] + 1 - previous['committed_prefix_count']
        # Before _storage_counts, a fresh component adds one root, then one
        # fallback prefix per member; an existing unmerged component adds at
        # most one fallback prefix per newly appended observation. Every new
        # group has >=1 newly appended observation, so roots <= new rows.
        # Old predecessor groups are disjoint, so without component 258 the
        # sum of old members materialized by all merges is <= old_other.
        upper_without_giant_merge = old_other + 2 * max_new
        # A merge that includes 258 creates a fresh kernel whose only initial
        # prefix is root. Its complete fallback has >= giant members. Each
        # traversal depth is new, hence >= giant prefix inserts plus the root.
        lower_with_giant_merge = giant + 1
        assert (minimum_net_growth, upper_without_giant_merge, lower_with_giant_merge) == (29307, 776, 34357)
        assert upper_without_giant_merge < minimum_net_growth < lower_with_giant_merge
    finally:
        db.close()
    assert sha(database) == DB_SHA
    proof = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'kind': 'conditional_static_merge_bound_not_transaction_observation',
        'previous_frontier_bound': str(prior), 'previous_frontier_bound_sha256': PREVIOUS_SHA,
        'committed_database_sha256': DB_SHA, 'source_sha256': sources,
        'committed_prefixes': previous['committed_prefix_count'],
        'original_prefix_limit': config['max_total_prefix_nodes'],
        'committed_live_component_count': len(rows), 'committed_live_components_and_member_counts': rows,
        'component_258_members': giant, 'all_other_live_members': old_other,
        'original_max_new_observations_per_event': max_new,
        'necessary_net_prefix_growth_to_trigger_guard': minimum_net_growth,
        'upper_growth_without_component_258_merge': upper_without_giant_merge,
        'minimum_growth_with_component_258_merge': lower_with_giant_merge,
        'conditional_inference': 'If the frozen code ran from the preserved committed component state without unobserved corruption or mutation, the saved pre-allocation guard implies component 258 was included in a merge restart. Its fresh fallback alone creates at least 34357 prefix rows including the root, exceeding the original remaining prefix capacity of 29306.',
        'limitations': [
            'The failed transaction rolled back; its in-memory component changes, counters and exact new input were not recorded or replayed.',
            'This is a source-and-state bound, not a direct observation or proof of the underlying reason for the merge.',
            'It does not establish that a storage representation change would preserve the original logical capacity contract.',
        ],
        'no_failed_event_replayed': True, 'budgets_and_tolerances_unchanged': True,
        'original_data_and_failed_artifacts_preserved': True, 'scientific_acceptance': False,
    }
    with OUTPUT.open('x') as f:
        json.dump(proof, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'path': str(OUTPUT), 'sha256': sha(OUTPUT),
                      'component_258_members': giant, 'other_members': old_other,
                      'max_without_merge': upper_without_giant_merge,
                      'min_growth_needed': minimum_net_growth,
                      'min_if_merged': lower_with_giant_merge, 'failed_event_replayed': False}))


if __name__ == '__main__':
    main()
