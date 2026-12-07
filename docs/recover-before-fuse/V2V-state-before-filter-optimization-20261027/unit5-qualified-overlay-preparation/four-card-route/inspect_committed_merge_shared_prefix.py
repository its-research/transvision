"""Compare real pre-failure predecessor/fallback paths without replay.

This only verifies immutable prefix objects and their member context. It does
not establish factor, state, prediction, audit or budget equivalence.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

BASE = Path('/Volumes/Data/test/recover-before-fuse')
RESULTS = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350'
DB = RESULTS / 'original-committed-state.sqlite'
OUT = RESULTS / 'committed-merge-prefix-sharing-readonly-20261028.json'
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def chain(db, component, handle, depth):
    rows, handles = {}, {}
    while True:
        row = db.execute(f'SELECT h,parent,depth,choice,root,previous_root,jumps,sha FROM pc{component}_prefixes WHERE h=?', (handle,)).fetchone()
        assert row is not None and row[2] == depth and handle == row[0]
        rows[depth] = row
        handles[handle] = depth
        if depth == 0:
            assert handle == 0 and row[1] is None
            break
        handle, depth = row[1], depth - 1
    return rows, handles


def refs(row, handles):
    previous = None if row[5] is None else handles[row[5]]
    return previous, tuple(handles[h] for h in json.loads(row[6]))


def main():
    assert not OUT.exists() and sha(DB) == DB_SHA
    prior = RESULTS / 'preallocation-large-component-merge-bound-20261028.json'
    assert sha(prior) == 'b818fe15373ae385ed3a5d2b9fe31461c8c396b3c0340589cc230ff44855002e'
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        old_state = json.loads(db.execute("SELECT v FROM pc256_meta WHERE k='state'").fetchone()[0])
        audit = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=270').fetchone()[0])
        summary = next(item for item in audit['components'] if item['component'] == 258)
        assert summary['merge_restart'] is True and summary['predecessors'] == [246, 256]
        assert (old_state['n'], old_state['output']) == (34093, 34767)
        assert (summary['nodes'], summary['fallback_handle']) == (34228, 34228)
        old_members = [r[0] for r in db.execute('SELECT global_i FROM component_members WHERE component=256 ORDER BY local_i')]
        new_members = [r[0] for r in db.execute('SELECT global_i FROM component_members WHERE component=258 ORDER BY local_i')]
        assert len(old_members) == 34093 and len(new_members) == 34356
        common = next((i for i, (a, b) in enumerate(zip(old_members, new_members)) if a != b), min(len(old_members), len(new_members)))
        assert common == 32378 and old_members[common] == 32621 and new_members[common] == 32620
        old_rows, old_handles = chain(db, 256, old_state['output'], old_state['n'])
        new_rows, new_handles = chain(db, 258, summary['fallback_handle'], summary['nodes'])
        h = hashlib.sha256()
        for depth in range(common + 1):
            a, b = old_rows[depth], new_rows[depth]
            assert (a[2], a[3], a[4], a[7]) == (b[2], b[3], b[4], b[7])
            assert refs(a, old_handles) == refs(b, new_handles)
            if depth:
                assert old_members[depth - 1] == new_members[depth - 1]
            canonical = [depth, a[3], a[4], a[7], refs(a, old_handles), None if not depth else old_members[depth - 1]]
            h.update(json.dumps(canonical, separators=(',', ':'), allow_nan=False).encode() + b'\n')
        # Prefix SHA omits the underlying global member identity. Once the
        # member order diverges, SHA may still match and must not be treated
        # as proof that the contextual prefix is the same.
        first_context_divergence = common + 1
        old_at_divergence = old_rows[first_context_divergence]
        new_at_divergence = new_rows[first_context_divergence]
        first_digest_difference = next(
            (d for d in range(first_context_divergence, min(old_state['n'], summary['nodes']) + 1)
             if old_rows[d][7] != new_rows[d][7]), None)
    finally:
        db.close()
    assert sha(DB) == DB_SHA
    proof = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'committed event ordinal270 only; predecessor256 output vs component258 merged fallback',
        'database_sha256': DB_SHA, 'previous_failed_merge_inference': str(prior),
        'previous_failed_merge_inference_sha256': sha(prior),
        'old_component': 256, 'new_component': 258, 'event_ordinal': 270,
        'old_output_handle': 34767, 'new_original_fallback_handle': 34228,
        'same_ordered_members_and_prefix_nodes_excluding_root': common,
        'same_normalized_prefix_nodes_including_root': common + 1,
        'first_different_old_global_i': old_members[common],
        'first_different_new_global_i': new_members[common],
        'first_context_divergence_depth': first_context_divergence,
        'sha_equal_despite_different_members_at_first_divergence': old_at_divergence[7] == new_at_divergence[7],
        'old_sha_at_context_divergence': old_at_divergence[7],
        'new_sha_at_context_divergence': new_at_divergence[7],
        'first_digest_difference_depth_if_any': first_digest_difference,
        'checked_fields': ['ordered_global_member', 'depth', 'choice', 'root', 'prefix_sha256',
                           'previous_root_depth', 'jump_ancestor_depths'],
        'normalized_common_path_sha256': h.hexdigest(),
        'different_component_namespace_tables': True,
        'does_not_prove': ['weight equality', 'state equality', 'prediction equality',
                           'audit equality', 'failed event predecessor set',
                           'compatibility of unique-node accounting with the original budget contract'],
        'failed_event_replayed': False, 'original_database_and_code_modified': False,
        'numeric_acceptance': False, 'new_runtime_started': False,
    }
    with OUT.open('x') as f:
        json.dump(proof, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'path': str(OUT), 'sha256': sha(OUT),
                      'normalized_common_prefix_nodes': common + 1,
                      'first_divergence_depth': common + 1, 'failed_event_replayed': False}))


if __name__ == '__main__':
    main()
