"""Two finite frozen-oracle branches, at identical saved causal inputs/time."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import platform
import sqlite3
import sys
import time
sys.dont_write_bytecode = True
BASE = Path('/Volumes/Data/test/recover-before-fuse')
WITNESS = BASE / 'seed3407-protocol-eligible-witness-0001-16-20261025'
REPORT = WITNESS / 'independent-frontier-to-output-witness.json'
ORACLE = BASE / 'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py'
ORACLE_SHA = '46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
DB = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank1-unpack/rank-1/0001/sequence-0.sqlite'
DB_SHA = '90e1a0f12a527d4e154e7510fbd3eb9f1e4074e61ed760f066cf065786b16e16'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()

def dump(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def serial(rows):
    return [{k: v.tolist() if hasattr(v, 'tolist') else v for k, v in row.items()} for row in rows]

def main():
    assert not sys.flags.optimize
    out = WITNESS / 'same-state-branch-comparison'
    assert not out.exists()
    assert sha(REPORT) == '14bfc97c6bbab52977ad9b50d3a5030154d86d3840727620faa905283c909022'
    assert sha(ORACLE) == ORACLE_SHA and sha(DB) == DB_SHA
    witness = json.loads(REPORT.read_bytes())
    spec = importlib.util.spec_from_file_location('frozen_witness_fresh_oracle', ORACLE)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    assert oracle.ATOL == oracle.RTOL == 1e-08
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA query_only=ON')
    meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
    config, sequence = (meta['config']['state'], meta['sequence_id'])
    saved = []
    for ordinal in (15, 16):
        raw = db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
        saved.append((json.loads(raw[0]), json.loads(raw[1])))
    before, current = saved
    prediction, audit = current
    old = next((c for c in before[1]['components'] if c['component'] == 60))
    component = next((c for c in audit['components'] if c['component'] == 60))
    reference = prediction['box_reference_timestamp_us']
    decision = prediction['decision_timestamp_us']
    assert decision == witness['current_decision_us'] and component['output_handle'] == witness['selected_current_handle']
    assert audit['rescored_rows'] == [] and (not component['expired_output_only'])
    kernel = oracle.Kernel(db, 60)
    selected_groups, selected_labels = kernel.groups(component['output_handle'])
    fallback_groups, fallback_labels = kernel.groups(component['fallback_handle'])
    _, old_labels = kernel.groups(old['output_handle'])
    assert fallback_labels[:old['nodes']] == old_labels
    assert len(selected_labels) == len(fallback_labels) == component['nodes']
    cursor = component['fallback_handle']
    appended = 0
    while True:
        row = db.execute('SELECT parent,depth,choice FROM pc60_prefixes WHERE h=?', (cursor,)).fetchone()
        assert row is not None
        if row[1] == old['nodes']:
            assert cursor == old['output_handle']
            break
        assert row[1] > old['nodes'] and row[2] == -1
        cursor = row[0]
        appended += 1
    assert appended == component['nodes'] - old['nodes']
    for groups in (selected_groups, fallback_groups):
        assert all((row['node']['information_us'] <= row['node']['arrival_us'] <= decision for rows in groups.values() for row in rows))
    wall, cpu = (time.monotonic(), time.process_time())
    selected = kernel.outputs(component['output_handle'], reference, config, sequence, decision)
    fallback = kernel.outputs(component['fallback_handle'], reference, config, sequence, decision)
    elapsed, cpu_seconds = (time.monotonic() - wall, time.process_time() - cpu)
    actual = {p['track_id']: p for p in prediction['predictions']}
    maximum = 0.0
    for row in selected:
        got = actual[row['track_id']]
        assert got['class_label'] == row['class_label']
        for key in ('mean', 'covariance', 'score'):
            maximum = max(maximum, oracle.close(got[key], row[key]))
    selected_by_id, fallback_by_id = ({p['track_id']: p for p in rows} for rows in (selected, fallback))
    differences = []
    for identity in sorted(set(selected_by_id) & set(fallback_by_id)):
        a, b = (selected_by_id[identity], fallback_by_id[identity])
        values, within = ({}, True)
        for key in ('mean', 'covariance', 'score'):
            left, right = (oracle.np.asarray(a[key]), oracle.np.asarray(b[key]))
            values[key] = float(oracle.np.max(oracle.np.abs(left - right)))
            within = within and bool(oracle.np.allclose(left, right, atol=1e-08, rtol=1e-08))
        differences.append(dict(track_id=identity, max_absolute_difference=values, same_class=a['class_label'] == b['class_label'], within_original_tolerance=within))
    target_ids = sorted({r['recovered_root_track_id'] for r in witness['changed_old_identity_assignments'] if r['recovered_identity_present_in_current_emission']})
    assert len(target_ids) == 3 and set(target_ids) <= set(selected_by_id)
    assert len(selected_by_id)==len(selected) and len(fallback_by_id)==len(fallback)
    linked = [r for r in differences if r['track_id'] in target_ids]
    by_target = {r['track_id']:r for r in linked}
    target_status = [dict(track_id=identity,absent_from_control=identity not in fallback_by_id,state_or_class_differs_under_original_tolerance=identity not in fallback_by_id or not by_target[identity]['within_original_tolerance'] or not by_target[identity]['same_class']) for identity in target_ids]
    target_added = any(r['absent_from_control'] for r in target_status)
    target_changed = any(r['state_or_class_differs_under_original_tolerance'] for r in target_status)
    assert db.total_changes == 0
    db.close()
    assert sha(DB) == DB_SHA and sha(ORACLE) == ORACLE_SHA and ('torch' not in sys.modules)
    out.mkdir()
    dump(out / 'selected-fresh-outputs.json', serial(selected))
    dump(out / 'old-output-extension-fresh-outputs.json', serial(fallback))
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), reader_sha256=sha(Path(__file__)), witness_sha256=sha(REPORT), database_sha256=DB_SHA, oracle_sha256=ORACLE_SHA, sequence=sequence, component=60, event_ordinal=16, reference_us=reference, decision_us=decision, selected_handle=component['output_handle'], control_handle=component['fallback_handle'], control='Original saved fallback, verified as exact previous output plus births for new observations', observations_per_branch=component['nodes'], selected_outputs=len(selected), control_outputs=len(fallback), selected_output_matches_original_emission_at_original_tolerance=True, max_selected_to_stored_absolute_error=maximum, atol=1e-08, rtol=1e-08, selected_only_track_ids=sorted(set(selected_by_id) - set(fallback_by_id)), control_only_track_ids=sorted(set(fallback_by_id) - set(selected_by_id)), common_identity_state_comparisons=differences, recovered_target_ids=target_ids, any_recovered_target_absent_from_control=target_added, any_recovered_target_state_differs_under_original_tolerance=target_changed, recovered_targets=target_status, recovered_target_state_comparisons=linked, numpy_version=oracle.np.__version__, platform=platform.platform(), wall_seconds_for_two_branches=elapsed, process_CPU_seconds_for_two_branches=cpu_seconds, benchmark_or_same_resource_claim=False, full_replay_repeated=False, neural_model_repeated=False, original_database_unchanged=True, teacher_modified=False, limitations=['Same-input, same-time conditional branch output comparison; not an executed alternative replay trajectory.', 'No ground-truth identity correctness, FP/FN, metric benefit or general recovery advantage follows.', 'One selected supplied train witness; no prevalence estimate and no full F/A-K acceptance.'], full_F_accepted=False, full_A_K_accepted=False)
    dump(out / 'independent-same-state-output-comparison.json', result)
    print(json.dumps(dict(report=str(out / 'independent-same-state-output-comparison.json'), sha256=sha(out / 'independent-same-state-output-comparison.json'), stored_error=maximum, selected_outputs=len(selected), control_outputs=len(fallback), recovered_target_output_differs=target_changed, target_comparison=linked)))
if __name__ == '__main__':
    main()
