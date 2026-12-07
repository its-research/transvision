"""Compare another already committed merge, without executing a replay."""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
RESULTS = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350'
DB = RESULTS / 'original-committed-state.sqlite'
OUT = RESULTS / 'two-committed-merge-prefix-contexts-20261028.json'
FIRST = RESULTS / 'committed-merge-prefix-sharing-readonly-20261028.json'
FIRST_SHA = '3f5cae19226742f8d3fd308e17096865e086b6675912324d26336329fa65e24a'
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists() and sha(DB) == DB_SHA and sha(FIRST) == FIRST_SHA
    first = json.loads(FIRST.read_bytes())
    assert first['same_normalized_prefix_nodes_including_root'] == 32379
    helper = HERE / 'inspect_committed_merge_shared_prefix.py'
    spec = importlib.util.spec_from_file_location('committed_prefix_reader', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        old = json.loads(db.execute("SELECT v FROM pc252_meta WHERE k='state'").fetchone()[0])
        later = json.loads(db.execute("SELECT v FROM pc256_meta WHERE k='state'").fetchone()[0])
        audit = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=267').fetchone()[0])
        new = next(x for x in audit['components'] if x['component'] == 256)
        assert new['merge_restart'] is True and 252 in new['predecessors']
        assert (old['n'], old['output'], new['nodes'], new['fallback_handle']) == (33485, 34407, 33838, 33838)
        old_members = [i for i, in db.execute('SELECT global_i FROM component_members WHERE component=252 ORDER BY local_i')]
        new_members = [i for i, in db.execute('SELECT global_i FROM component_members WHERE component=256 ORDER BY local_i')]
        common = next((i for i, (a, b) in enumerate(zip(old_members, new_members)) if a != b), min(len(old_members), len(new_members)))
        assert common == 29162 and (old_members[common], new_members[common]) == (29393, 29392)
        old_rows, old_handles = module.chain(db, 252, old['output'], old['n'])
        new_rows, new_handles = module.chain(db, 256, new['fallback_handle'], new['nodes'])
        later_rows, later_handles = module.chain(db, 256, later['output'], later['n'])
        normalized = hashlib.sha256()
        first_later_handle_difference = None
        for depth in range(common + 1):
            a, b, c = old_rows[depth], new_rows[depth], later_rows[depth]
            assert (a[2], a[3], a[4], a[7]) == (b[2], b[3], b[4], b[7])
            assert module.refs(a, old_handles) == module.refs(b, new_handles)
            if depth:
                assert old_members[depth - 1] == new_members[depth - 1]
            if first_later_handle_difference is None and b[0] != c[0]:
                first_later_handle_difference = depth
            normalized.update(json.dumps([depth, a[3], a[4], a[7], module.refs(a, old_handles),
                                          None if not depth else old_members[depth - 1]],
                                         separators=(',', ':'), allow_nan=False).encode() + b'\n')
    finally:
        db.close()
    assert sha(DB) == DB_SHA
    proof = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'committed event ordinal267, predecessor252 output vs component256 merged fallback',
        'database_sha256': DB_SHA, 'previous_committed_comparison': str(FIRST),
        'previous_committed_comparison_sha256': FIRST_SHA,
        'helper_path': str(helper), 'helper_sha256': sha(helper),
        'old_component': 252, 'new_component': 256, 'event_ordinal': 267,
        'old_output_handle': 34407, 'new_fallback_handle': 33838,
        'same_ordered_members_and_normalized_prefix_nodes_excluding_root': common,
        'same_normalized_prefix_nodes_including_root': common + 1,
        'first_old_global_i_after_common_context': old_members[common],
        'first_new_global_i_after_common_context': new_members[common],
        'first_later_256_output_handle_difference_within_common_context': first_later_handle_difference,
        'normalized_common_path_sha256': normalized.hexdigest(),
        'checked_fields': ['ordered_global_member', 'depth', 'choice', 'root', 'prefix_sha256',
                           'previous_root_depth', 'jump_ancestor_depths'],
        'does_not_prove': ['actual failed transaction', 'full-state equality', 'factor equality',
                           'prediction and audit equality', 'budget accounting compatibility'],
        'failed_event_replayed': False, 'original_database_and_code_modified': False,
        'numeric_acceptance': False, 'new_runtime_started': False,
    }
    with OUT.open('x') as destination:
        json.dump(proof, destination, indent=2, ensure_ascii=False)
        destination.write('\n')
    print(json.dumps({'path': str(OUT), 'sha256': sha(OUT), 'new_shared_contextual_prefix_nodes': common + 1,
                      'previous_shared_contextual_prefix_nodes': first['same_normalized_prefix_nodes_including_root'],
                      'later_256_handle_first_difference': first_later_handle_difference,
                      'failed_event_replayed': False}))


if __name__ == '__main__':
    main()
