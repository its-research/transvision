"""Independent recursive-SQL integer path readback, not a numerical oracle."""
from pathlib import Path
from collections import Counter
import argparse
import datetime
import hashlib
import json
import sqlite3
import tarfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def original_path_cte(db, component, handle):
    assert type(component) is int and component in (38, 39, 40)
    table = 'pc%d_prefixes' % component
    records = db.execute('WITH RECURSIVE chain(h,parent,depth,choice,root,sha) AS ('
        f'SELECT h,parent,depth,choice,root,sha FROM {table} WHERE h=? UNION ALL '
        f'SELECT p.h,p.parent,p.depth,p.choice,p.root,p.sha FROM {table} p '
        'JOIN chain c ON p.h=c.parent WHERE c.h<>0) '
        'SELECT h,parent,depth,choice,root,sha FROM chain ORDER BY depth', (handle,)).fetchall()
    assert records and records[0][0] == records[0][2] == 0
    previous = records[0]
    roots = []
    for row in records[1:]:
        h, parent, depth, choice, root, digest = row
        assert parent == previous[0] < h and depth == len(roots)+1
        assert -1 <= choice < len(roots)
        assert root == (len(roots) if choice == -1 else roots[choice])
        assert hashlib.sha256(canon([previous[5], len(roots), choice, root])).hexdigest() == digest
        roots.append(root)
        previous = row
    members = [r[0] for r in db.execute('SELECT global_i FROM component_members WHERE component=? '
        'ORDER BY local_i LIMIT ?', (component, len(roots)))]
    assert len(members) == len(roots)
    return dict(members=members, direct_local_roots=roots,
        direct_global_roots=[members[r] for r in roots], class_sha256=records[-1][5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--readback', required=True, type=Path)
    args = parser.parse_args()
    folder = args.readback.absolute()
    assert folder.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    output = folder/'independent-SQL-lineage-and-output-readback.json'
    assert not output.exists()
    proof = json.loads((folder/'source-byte-readback.json').read_bytes())
    analysis_path = folder/'downstream-output-and-lineage-analysis.json'
    analysis = json.loads(analysis_path.read_bytes())
    lineage = json.loads((folder/'selected-root-lineage.json').read_bytes())
    for pin in [analysis['source_byte_readback'], analysis['integer_root_lineage']]:
        assert ref(Path(pin['path'])) == pin
    database, archive = [Path(proof[k]['path']) for k in ['original_database', 'original_off_archive']]
    before = {str(p): p.stat() for p in [database, archive]}
    assert ref(database) == proof['original_database']
    assert ref(archive) == proof['original_off_archive']
    with tarfile.open(archive, 'r:gz') as stream:
        raw = stream.extractfile('rank-2/0002/sequence-0.sqlite').read()
    assert hashlib.sha256(raw).hexdigest() == proof['original_off_database_SHA']
    main_db = sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1', uri=True)
    off_db = sqlite3.connect(':memory:')
    off_db.deserialize(raw)
    del raw
    off_db.execute('PRAGMA query_only=ON')
    snapshots, actual_events = {}, {}
    for side, db in [('main', main_db), ('off', off_db)]:
        snapshots[side], actual_events[side] = {}, []
        for ordinal in range(6):
            prediction, audit = db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
            assert bytes(prediction) == (folder/side/('event%d-prediction.json' % ordinal)).read_bytes()
            assert bytes(audit) == (folder/side/('event%d-audit.json' % ordinal)).read_bytes()
            actual_events[side].append((json.loads(prediction), json.loads(audit)))
        for event, component in [(3, 38), (3, 39), (4, 40)]:
            audit = actual_events[side][event][1]
            choice = next(c for c in audit['components'] if c['component'] == component)
            value = original_path_cte(db, component, choice['output_handle'])
            assert value['class_sha256'] == choice['output_sha256']
            recorded = lineage['sides'][side]['event%d-component%d' % (event, component)]
            assert value['class_sha256'] == recorded['selected_class_sha256']
            for field in ['members', 'direct_local_roots', 'direct_global_roots']:
                assert value[field] == recorded[field]
            snapshots[side]['event%d-component%d' % (event, component)] = value
        db.close()
    a, b = actual_events['main'], actual_events['off']
    assert all(canon(a[i][0]) == canon(b[i][0]) for i in range(4))
    assert Counter(canon(r) for r in a[4][0]['predictions']) != Counter(canon(r) for r in b[4][0]['predictions'])
    assert [len(x[4][0]['predictions']) for x in [a, b]] == [34, 38]
    for i in range(6):
        assert a[i][1]['factor_rows_sha256'] == b[i][1]['factor_rows_sha256']
        assert canon(a[i][1]['appended_rows']) == canon(b[i][1]['appended_rows'])
        assert a[i][1]['rescored_rows'] == b[i][1]['rescored_rows'] == []
    off_component = next(c for c in b[4][1]['components'] if c['component'] == 40)
    main_vector = snapshots['main']['event4-component40']['direct_local_roots']
    off_vector = snapshots['off']['event4-component40']['direct_local_roots']
    admitted = {}
    for side, vector in [('main', main_vector), ('off', off_vector)]:
        admitted[side] = [tuple(vector[i] for i in indices) in {tuple(v) for v in variants}
            for indices, variants in off_component['historical_support']['clauses']]
    assert admitted == dict(main=[False, False], off=[True, True])
    for side, records in snapshots.items():
        current = records['event4-component40']
        labels = dict(zip(current['members'], current['direct_global_roots']))
        old = records['event3-component39']
        assert [labels[g] for g in old['members']] == old['direct_global_roots']
    assert not analysis['event4_current_output_difference_uniquely_attributed_to_event3_component39']
    for p in [database, archive]:
        current, prior = p.stat(), before[str(p)]
        assert (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns) == (
            prior.st_dev, prior.st_ino, prior.st_size, prior.st_mtime_ns, prior.st_ctime_ns)
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
        kind='independent_recursive_SQL_original_prefix_integer_and_output_readback_v1',
        entry=ref(Path(__file__)), analysis=ref(analysis_path),
        original_database_full_SHA_rechecked=True, original_off_archive_and_member_full_SHA_rechecked=True,
        raw_events0to5_prediction_and_audit_bytes_rechecked=True,
        recursive_SQL_path_construction_separate_from_first_Python_parent_walker=True,
        integer_depth_parent_root_and_prefix_hash_chains_checked=6,
        all_original_path_root_vectors_match_first_reader=True,
        first_payload_difference_event=4, committed_prediction_counts=[34, 38],
        same_logged_cumulative_factors_and_no_old_rescore_events=6,
        exact_off_clause_tuple_membership=admitted,
        both_event4_selected_classes_preserve_their_event3_component39_roots=True,
        extra_component38_change_prevents_unique_event3_attribution=True,
        model_state_factor_or_probability_recomputed=False, GT_or_native_metrics_run=False,
        same_prestate_causal_intervention_proven=False, new_qualified_sequences=0,
        full_F_H_or_A_K_accepted=False)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(output=str(output), original_sources_and_six_integer_paths_verified=True,
        first_actual_output_difference=4, independent_causal_quality_claim=False)))


if __name__ == '__main__':
    main()
