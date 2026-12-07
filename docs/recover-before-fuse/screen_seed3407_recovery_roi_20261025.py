"""All predeclared nonmerge candidates; class/pose ROI only, no GT matching."""
from pathlib import Path
from collections import OrderedDict
import datetime
import hashlib
import json
import math
import sqlite3
import sys
import traceback
import zipfile

BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
INDEX = DOC / 'SPD-seed3407-real-recovery-candidate-index-current.json'
DIAGNOSTIC = DOC / 'SPD-seed3407-full-train-GT-assignment-diagnostic-current.json'
BYTE = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407'
ARCHIVE = BASE / 'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip'
OUT = BASE / 'seed3407-all-declared-recovery-ROI-screen-20261025'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def main():
    assert not sys.flags.optimize and not OUT.exists()
    assert sha(INDEX) == '81efaac1c8a30a588f78b0c652a3b03cf0a9f3823a95f6f0d1083b2bec674f61'
    assert sha(DIAGNOSTIC) == 'b8be30dc8be87267d41e0d892a46f527b9fb487fb04ab134fc2932d3330e7752'
    assert sha(ARCHIVE) == '10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1'
    index, diagnostic = json.loads(INDEX.read_bytes()), json.loads(DIAGNOSTIC.read_bytes())
    assert sha(Path(index['main_acceptance_path'])) == index['main_acceptance_sha256'] == '028611d23af082106dfe722d37f802af72ddf12229adcc7b498da0b8c03d4e20'
    accepted = json.loads(Path(index['main_acceptance_path']).read_bytes())
    assert accepted['completed_sequences'] == 46 and accepted['completed_events'] == 7445
    recovered = []
    for spec in index['sequence_reports']:
        assert sha(Path(spec['path'])) == spec['sha256']
        report = json.loads(Path(spec['path']).read_bytes())
        assert report['sequence_id'] == spec['sequence_id'] and report['database_sha256'] == spec['database_sha256']
        assert report['structure']['strict_explicit_residual_partition_pass'] is True
        assert report['fresh_state']['stored_states_and_chosen_outputs_checked'] is True
        assert report['conditional_action_search']['all_selected_actions_raw_support_legal'] is True
        recovered.extend(dict(sequence_id=report['sequence_id'],**row) for row in report['structure']['recoveries'])
    index['all_model_recovery_records'] = len(recovered)
    index['candidate_events'] = [row for row in recovered if not row['merge_projection'] and not row['expired_output_only'] and not row['previously_discovered'] and row['predecessor_handle'] is not None]
    index['nonmerge_unexpired_previously_undiscovered_with_predecessor'] = len(index['candidate_events'])
    index['derived_from_exact_46_original_structure_reports'] = True

    assert index['all_model_recovery_records'] == 728
    assert index['nonmerge_unexpired_previously_undiscovered_with_predecessor'] == len(index['candidate_events']) == 642
    assert diagnostic['index_sha256'] == sha(INDEX)
    reports = {r['sequence_id']: r for r in index['sequence_reports']}
    diag = {r['sequence']: r for r in diagnostic['results']}
    assert len(reports) == len(diag) == 46
    OUT.mkdir()
    write(OUT/'derived-full-candidate-index.json',index)
    (OUT/'reader-source.py').write_bytes(Path(__file__).read_bytes())
    records, databases = [], []
    try:
        with zipfile.ZipFile(ARCHIVE) as archive, (OUT/'candidates.jsonl').open('x') as output:
            for sid in sorted(reports):
                candidates = [r for r in index['candidate_events'] if r['sequence_id'] == sid]
                if not candidates:
                    continue
                report = reports[sid]
                assert sha(Path(report['path'])) == report['sha256']
                paths = list(BYTE.glob(f'rank*-unpack/rank-*/{sid}/sequence-*.sqlite'))
                assert len(paths) == 1
                path = paths[0]
                assert sha(path) == report['database_sha256'] == diag[sid]['database_sha256']
                db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
                db.execute('PRAGMA query_only=ON')
                event_cache, label_cache, member_cache = OrderedDict(), OrderedDict(), {}
                diag_events = {e['event']: e for e in diag[sid]['events']}

                def event(ordinal):
                    if ordinal not in event_cache:
                        row = db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (ordinal,)).fetchone()
                        assert row is not None
                        event_cache[ordinal] = (json.loads(row[0]), json.loads(row[1]))
                        if len(event_cache) > 16:
                            event_cache.popitem(last=False)
                    event_cache.move_to_end(ordinal)
                    return event_cache[ordinal]

                def labels(component, handle):
                    key = component, handle
                    if key not in label_cache:
                        cursor, chain, seen = handle, [], set()
                        while cursor:
                            assert cursor not in seen
                            seen.add(cursor)
                            row = db.execute(f'SELECT parent,depth,choice,root FROM pc{component}_prefixes WHERE h=?', (cursor,)).fetchone()
                            assert row is not None
                            chain.append(row)
                            cursor = row[0]
                        result = []
                        for parent, depth, choice, stored_root in reversed(chain):
                            assert depth == len(result) + 1 and -1 <= choice < len(result)
                            root = len(result) if choice == -1 else result[choice]
                            assert root == stored_root
                            result.append(root)
                        label_cache[key] = tuple(result)
                        if len(label_cache) > 128:
                            label_cache.popitem(last=False)
                    label_cache.move_to_end(key)
                    return label_cache[key]

                for candidate in sorted(candidates, key=lambda r: (r['event_ordinal'], r['current_component'])):
                    component, ordinal = candidate['current_component'], candidate['event_ordinal']
                    assert type(component) is int and component > 0
                    assert component == candidate['previous_component'] and not candidate['merge_projection']
                    assert not candidate['previously_discovered'] and not candidate['expired_output_only']
                    prediction, audit = event(ordinal)
                    current = next(c for c in audit['components'] if c['component'] == component)
                    assert current['output_handle'] == candidate['output_handle']
                    previous, previous_ordinal = None, ordinal-1
                    while previous is None:
                        assert previous_ordinal >= 0
                        previous = next((c for c in event(previous_ordinal)[1]['components'] if c['component'] == component), None)
                        if previous is None:
                            previous_ordinal -= 1
                    old, new = labels(component, previous['output_handle']), labels(component, current['output_handle'])
                    assert len(old) == previous['nodes'] and len(new) == current['nodes'] and len(old) <= len(new)
                    if component not in member_cache:
                        member_cache[component] = dict(db.execute('SELECT local_i,global_i FROM component_members WHERE component=?', (component,)))
                    members = member_cache[component]
                    recorded = diag_events[ordinal]
                    assert recorded['prediction_commit'] == prediction['commit_sha256'] and recorded['frame'] == prediction['frame_id']
                    pose_name = 'V2X-Seq-SPD/vehicle-side/calib/novatel_to_world/' + prediction['frame_id'] + '.json'
                    pose_raw = archive.read(pose_name)
                    assert hashlib.sha256(pose_raw).hexdigest() == recorded['members_sha256']['world']
                    pose = json.loads(pose_raw)
                    ego = [float(x[0]) for x in pose['translation']]
                    actual = {r['track_id']: r for r in prediction['predictions']}
                    affected, changed = {}, 0
                    for local, (old_root, root) in enumerate(zip(old, new)):
                        if old_root == root:
                            continue
                        changed += 1
                        raw = json.loads(db.execute('SELECT raw FROM observations WHERE i=?', (members[root],)).fetchone()[0])
                        identity = sid + ':' + digest(['forest-birth', raw['node']['node_id']])[:24]
                        if identity not in actual:
                            continue
                        emitted = actual[identity]
                        distance = math.hypot(emitted['mean'][0]-ego[0], emitted['mean'][1]-ego[1])
                        affected[identity] = dict(class_label=emitted['class_label'], XY_from_ego_m=distance,
                                                 original_car_strict50m_ROI=emitted['class_label'] == 'car' and distance < 50)
                    record = dict(sequence=sid, event_ordinal=ordinal, previous_component_event_ordinal=previous_ordinal,
                                  frame_id=prediction['frame_id'], prediction_commit=prediction['commit_sha256'],
                                  component=component, original_candidate_predecessor=candidate['predecessor_handle'],
                                  database_sha256=report['database_sha256'], changed_old_assignments=changed,
                                  visible_affected_identities=affected,
                                  eligible_visible_identity_count=sum(v['original_car_strict50m_ROI'] for v in affected.values()),
                                  pose_member=pose_name, pose_member_sha256=recorded['members_sha256']['world'],
                                  GT_matching_outcome_used=False)
                    output.write(json.dumps(record, allow_nan=False) + '\n')
                    output.flush()
                    records.append(record)
                assert db.total_changes == 0
                db.close()
                assert sha(path) == report['database_sha256']
                databases.append(dict(sequence=sid, path=str(path), sha256=report['database_sha256'], unchanged=True))
                print(json.dumps(dict(stage='protocol_ROI_sequence_screen_complete', sequence=sid,
                                      candidates_done=len(records), total_candidates=642,
                                      candidates_with_eligible_emitted_identity=sum(r['eligible_visible_identity_count'] > 0 for r in records))), flush=True)
        assert len(records) == 642
        eligible = [r for r in records if r['eligible_visible_identity_count'] > 0]
        result = dict(
            at=datetime.datetime.now().astimezone().isoformat(), reader_sha256=sha(Path(__file__)),
            original_candidate_index_sha256=sha(INDEX), original_diagnostic_sha256=sha(DIAGNOSTIC),
            derived_candidate_index_sha256=sha(OUT/'derived-full-candidate-index.json'),
            original_GT_archive_sha256=sha(ARCHIVE), original_model_recovery_record_count=728,
            original_nonmerge_unexpired_undiscovered_candidates=642, screened_candidates=len(records),
            skipped_original_model_records_outside_predeclared_predicate=86,
            screened_sequence_databases=databases, candidate_rows_sha256=sha(OUT/'candidates.jsonl'),
            candidates_with_any_visible_affected_identity=sum(bool(r['visible_affected_identities']) for r in records),
            candidates_with_car_strict50m_eligible_identity=len(eligible),
            eligible_candidate_keys=[dict(sequence=r['sequence'], event_ordinal=r['event_ordinal'], component=r['component']) for r in eligible],
            eligibility='Frozen car class and XY distance from ego strictly below50m; no threshold, input or budget changes',
            GT_labels_read=False, GT_assignment_quality_used_for_selection=False,
            replay_or_neural_inference_repeated=False, teacher_modified=False,
            selected_case_scope='Eligibility screen only; every selected witness still needs independent residual-cover and same-state checks',
            physical_correctness_or_metric_benefit_accepted=False, full_F_accepted=False, full_A_K_accepted=False)
        write(OUT/'protocol-ROI-screen-summary.json', result)
        print(json.dumps(dict(stage='protocol_ROI_screen_complete', screened=642, eligible_candidates=len(eligible),
                              summary=str(OUT/'protocol-ROI-screen-summary.json'), sha256=sha(OUT/'protocol-ROI-screen-summary.json'))), flush=True)
    except BaseException:
        write(OUT/'failure.json', dict(traceback=traceback.format_exc(), partial_candidates_preserved=len(records),
                                     experimental_task_started=False, automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
