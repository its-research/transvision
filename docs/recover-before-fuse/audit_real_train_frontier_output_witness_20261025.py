"""Finite read-only recovery witness extraction; no tracker/model imports."""
from pathlib import Path
import datetime
import hashlib
import json
import sqlite3

BASE = Path('/Volumes/Data/test/recover-before-fuse')
COHORT = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed1337'
ACCEPT = BASE / 'artifacts/rbf-final-forest-seed1337-after-prefetch-continuation-v1-20261005/independent-acceptance'
DB = COHORT / 'rank0-unpack/rank-0/0000/sequence-0.sqlite'
OUT = BASE / 'real-train-frontier-output-witness-20261025'
PINS = {
    COHORT / 'independent-byte-coverage-factor-admission.json': '8224ac254154c3b988e91c5952d09d6a5d43f222cbd912f4f6777cfce02e1a93',
    ACCEPT / 'acceptance.json': '6fc71405e6556380a30ee13b63854b39fdf58b60e29bda37af67416f19655226',
    DB: '3ad98698a7c42cb7f2f11f79370444f567b99eb92d04433b8139ad96e9ec47da',
    BASE / 'source-freezes/rbf-independent-exclusive-forest-structure-recovery-v1-20261002/oracle.py': '9db8a185698163081b18ac0beb7bf40ec408dfde8b5ac95c1d8786170797e939',
    BASE / 'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py': '46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def main():
    assert not __import__('sys').flags.optimize
    assert not OUT.exists()
    for path, pin in PINS.items():
        assert sha(path) == pin
    total = json.loads((ACCEPT / 'acceptance.json').read_bytes())
    report_path = ACCEPT / 'sequence-00.json'
    prior_report = json.loads(report_path.read_bytes())
    assert total['completed_sequences'] == 46 and total['completed_events'] == 7445
    assert prior_report['sequence_id'] == '0000' and prior_report['database_sha256'] == PINS[DB]
    assert prior_report['fresh_state']['stored_states_and_chosen_outputs_checked'] is True
    assert prior_report['conditional_action_search']['all_selected_actions_raw_support_legal'] is True
    assert prior_report['causal']['no_old_factor_rescore'] is True
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA query_only=ON')
    assert db.execute('PRAGMA query_only').fetchone()[0] == 1
    event_rows = []
    for ordinal in (5, 6):
        row = db.execute('SELECT ordinal,event_id,request,prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
        assert row is not None
        event_rows.append(dict(ordinal=row[0], event_id=row[1], request_sha256=row[2],
                               prediction_raw=row[3], audit_raw=row[4],
                               prediction=json.loads(row[3]), audit=json.loads(row[4])))
    old, new = event_rows
    previous = next(c for c in old['audit']['components'] if c['component'] == 70)
    current = next(c for c in new['audit']['components'] if c['component'] == 70)
    assert not current['merge_restart'] and not current['expired_output_only']
    assert 0 < previous['nodes'] <= current['nodes']
    assert new['audit']['previous_audit_sha256'] == hashlib.sha256(old['audit_raw']).hexdigest()
    assert new['prediction']['previous_commit_sha256'] == old['prediction']['commit_sha256']
    assert all(e['audit']['prediction_sha256'] == e['prediction']['commit_sha256'] for e in event_rows)
    assert old['audit']['configuration_sha256'] == new['audit']['configuration_sha256']
    assert old['audit']['rescored_rows'] == new['audit']['rescored_rows'] == []
    clock_old = old['prediction']['decision_timestamp_us']
    clock_new = new['prediction']['decision_timestamp_us']
    assert clock_old < clock_new

    def prefix(handle):
        row = db.execute('SELECT h,parent,depth,choice,root,sha FROM pc70_prefixes WHERE h=?', (handle,)).fetchone()
        assert row is not None and row[0] == handle
        return row

    def path(handle):
        result, seen = [], set()
        while handle:
            assert handle not in seen
            seen.add(handle)
            row = prefix(handle)
            parent = prefix(row[1])
            assert parent[2] == row[2] - 1
            result.append(row)
            handle = row[1]
        return list(reversed(result))

    def labels(rows):
        roots = []
        for index, row in enumerate(rows):
            assert row[2] == index + 1 and type(row[3]) is int and -1 <= row[3] < index
            root = index if row[3] == -1 else roots[row[3]]
            assert row[4] == root
            roots.append(root)
        return tuple(roots)

    selected = path(current['output_handle'])
    assert len(selected) == current['nodes'] and selected[-1][5] == current['output_sha256']
    projected = selected[:previous['nodes']]
    projected_roots = labels(projected)
    old_output_roots = labels(path(previous['output_handle']))
    previous_active_roots = {labels(path(r['handle'])) for r in previous['active']}
    assert projected_roots not in previous_active_roots and projected_roots != old_output_roots
    recovery = next(r for r in current['recovery_events'] if r['previous_component'] == 70)
    assert projected[-1][0] == recovery['predecessor_handle']
    assert recovery['predecessor_handle'] == projected[-1][0]
    assert recovery['projection_sha256'] == projected[-1][5]
    assert recovery['projection_nodes'] == len(projected)
    assert recovery['previously_unexpanded'] is True and recovery['previously_discovered'] is False

    covering = []
    for region in previous['frontier']:
        assert region['region_recipe'] == 'prefix_region_minus_retained_terminal_classes_v1'
        assert digest({k: v for k, v in region.items() if k != 'region_sha256'}) == region['region_sha256']
        prefix_roots = labels(path(region['handle']))
        exclusions = {labels(path(r['handle'])) for r in region['excluded_leaves']}
        if projected_roots[:len(prefix_roots)] == prefix_roots and projected_roots not in exclusions:
            covering.append(region)
    assert len(covering) == 1
    predecessor_handle = projected[-1][0]
    discovered = db.execute('SELECT decision_us FROM pc70_discovered WHERE h=?', (predecessor_handle,)).fetchone()
    # The frozen predicate is absence from the old discovered set. The old-depth
    # projection need not have a terminal-discovery row after the component grows.
    assert discovered is None or discovered[0] > clock_old
    current_discovered = db.execute('SELECT decision_us FROM pc70_discovered WHERE h=?', (current['output_handle'],)).fetchone()
    assert current_discovered is not None and clock_old < current_discovered[0] <= clock_new
    reported = next(r for r in prior_report['structure']['recoveries'] if r['event_ordinal'] == new['ordinal'] and r['current_component'] == 70)
    assert reported['prior_residual_region_sha256'] == covering[0]['region_sha256']
    assert reported['previously_discovered'] is False

    members = dict(db.execute('SELECT local_i,global_i FROM component_members WHERE component=70'))
    observations = {}
    slots = set()
    current_roots = labels(selected)
    for index, (node, root) in enumerate(zip(selected, current_roots)):
        assert db.execute('SELECT 1 FROM pc70_potentials WHERE i=? AND p=?', (index, node[3])).fetchone()
        raw = json.loads(db.execute('SELECT raw FROM observations WHERE i=?', (members[index],)).fetchone()[0])
        observations[index] = raw
        obs_node = raw['node']
        assert obs_node['information_us'] <= obs_node['arrival_us'] <= clock_new
        slot = (root, obs_node['source_id'], obs_node['frame_id'])
        assert slot not in slots
        slots.add(slot)
    actual_ids = {p['track_id'] for p in new['prediction']['predictions']}
    changes = []
    for index, (old_root, root) in enumerate(zip(old_output_roots, projected_roots)):
        if old_root == root:
            continue
        origin = observations[root]['node']['node_id']
        track_id = '0000:' + digest(['forest-birth', origin])[:24]
        changes.append(dict(local_observation=index, global_observation=members[index],
                            old_output_root=old_root, recovered_output_root=root,
                            recovered_root_track_id=track_id,
                            recovered_identity_present_in_current_emission=track_id in actual_ids))
    assert changes and any(r['recovered_identity_present_in_current_emission'] for r in changes)
    assert db.total_changes == 0
    db.close()
    assert sha(DB) == PINS[DB]
    OUT.mkdir()
    for event in event_rows:
        (OUT / f"event{event['ordinal']}-audit.json").write_bytes(event['audit_raw'])
        (OUT / f"event{event['ordinal']}-prediction.json").write_bytes(event['prediction_raw'])
    result = dict(
        checked_at=datetime.datetime.now().astimezone().isoformat(),
        reader=str(Path(__file__)), reader_sha256=sha(Path(__file__)),
        upstream_pins=[dict(path=str(p), sha256=h) for p, h in PINS.items()],
        upstream_sequence_report=str(report_path), upstream_sequence_report_sha256=sha(report_path),
        task_id=total['task_id'], seed=1337, sequence='0000', component=70,
        previous_event=old['event_id'], current_event=new['event_id'],
        previous_decision_us=clock_old, current_decision_us=clock_new,
        recovered_predecessor_handle=predecessor_handle,
        recovered_predecessor_discovery_us=None if discovered is None else discovered[0],
        current_complete_class_discovery_us=current_discovered[0],
        prior_frontier_cover_count=1, prior_residual_region=covering[0],
        old_output_and_active_identity_class_absence_independently_checked=True,
        selected_current_handle=current['output_handle'], selected_output_SHA=current['output_sha256'],
        current_raw_support_and_source_frame_exclusivity_checked=True,
        unchanged_config_and_no_rescore_in_records=True,
        old_audit_and_prediction_hash_chain_retained=True,
        changed_old_identity_assignments=changes,
        current_emission_contains_recovered_root_identity=True,
        earlier_failed_candidate_and_screening_record=str(BASE / 'real-train-frontier-output-witness-preparation-20261025/reader-v2-observation-and-screening.json'),
        original_database_byte_SHA_unchanged=True,
        upstream_fresh_state_check_reused_not_recomputed=True,
        supplied_train_frontier_to_current_legal_output_witness=True,
        limitations=[
            'Original supplied paired train cohort only; not held-out test performance or dataset protocol qualification.',
            'This proves a model identity-class/decision/output lineage witness, not physical identity correctness or metric improvement.',
            'No executed recovery-off counterfactual trajectory or same-resource comparison.',
            'Does not prove full-posterior optimality, informative regret bound, learned allocator advantage or full F/A-K acceptance.'],
        real_identity_risk_improvement_accepted=False, same_resource_comparison_accepted=False,
        replay_rerun=False, full_F_accepted=False, full_A_K_accepted=False)
    out = OUT / 'independent-frontier-to-output-witness.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(report=str(out), sha256=sha(out),
                          changed_old_assignments=len(changes),
                          assignments_linked_to_emitted_identity=sum(r['recovered_identity_present_in_current_emission'] for r in changes),
                          supplied_train_witness=True, physical_correctness_accepted=False)))


if __name__ == '__main__':
    main()
