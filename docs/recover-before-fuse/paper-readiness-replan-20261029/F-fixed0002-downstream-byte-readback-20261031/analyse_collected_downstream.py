"""Check collected event bytes and integer lineage; no model/oracle/GT execution."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(pin):
    path = Path(pin['path'])
    assert ref(path) == pin
    return path.read_bytes()


def projection(current, predecessor):
    inverse = {g: i for i, g in enumerate(current['members'])}
    assert set(predecessor['members']) <= set(inverse)
    return [current['direct_global_roots'][inverse[g]] for g in predecessor['members']]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--readback', type=Path, required=True)
    args = parser.parse_args()
    folder = args.readback.absolute()
    assert folder.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    out = folder/'downstream-output-and-lineage-analysis.json'
    assert not out.exists()
    proof = json.loads((folder/'source-byte-readback.json').read_bytes())
    lineage = json.loads((folder/'selected-root-lineage.json').read_bytes())
    checked(lineage['source_byte_readback'])
    assert proof['original_source_files_current_full_SHA_rechecked']
    assert lineage['original_source_SHA_rechecked']
    assert not lineage['same_prestate_single_event_intervention_proven']
    sides = {}
    for side, records in proof['raw_committed_event_payloads'].items():
        sides[side] = {}
        for record in records:
            prediction_raw = checked(record['prediction'])
            audit_raw = checked(record['audit'])
            sides[side][record['ordinal']] = dict(prediction_raw=prediction_raw,
                prediction=json.loads(prediction_raw), audit=json.loads(audit_raw))
    events = []
    for ordinal in range(6):
        a, b = sides['main'][ordinal], sides['off'][ordinal]
        ta = {r['track_id']: r for r in a['prediction']['predictions']}
        tb = {r['track_id']: r for r in b['prediction']['predictions']}
        assert len(ta) == len(a['prediction']['predictions'])
        assert len(tb) == len(b['prediction']['predictions'])
        common = sorted(set(ta)&set(tb))
        changes = [dict(track_id=k, differing_fields=sorted(
            field for field in set(ta[k])|set(tb[k]) if ta[k].get(field) != tb[k].get(field)))
            for k in common if canonical(ta[k]) != canonical(tb[k])]
        assert a['audit']['factor_rows_sha256'] == b['audit']['factor_rows_sha256']
        assert canonical(a['audit']['appended_rows']) == canonical(b['audit']['appended_rows'])
        assert not a['audit']['rescored_rows'] and not b['audit']['rescored_rows']
        events.append(dict(ordinal=ordinal, event_id=a['audit']['event_id'],
            main_predictions=len(ta), off_predictions=len(tb),
            committed_prediction_bytes_equal=a['prediction_raw'] == b['prediction_raw'],
            prediction_payloads_equal=canonical(a['prediction']['predictions']) == canonical(b['prediction']['predictions']),
            main_prediction_SHA=hashlib.sha256(a['prediction_raw']).hexdigest(),
            off_prediction_SHA=hashlib.sha256(b['prediction_raw']).hexdigest(),
            exact_common_track_payloads=len(common)-len(changes), changed_common_tracks=changes,
            main_only_track_ids=sorted(set(ta)-set(tb)), off_only_track_ids=sorted(set(tb)-set(ta)),
            cumulative_factor_commitments_equal=True, appended_factor_rows_equal=True,
            no_logged_old_row_rescore=True))
    assert all(e['committed_prediction_bytes_equal'] for e in events[:4])
    assert not events[4]['prediction_payloads_equal']
    assert (events[4]['main_predictions'], events[4]['off_predictions']) == (34, 38)
    assert len(events[4]['changed_common_tracks']) == 2
    for record in events[4]['changed_common_tracks']:
        assert record['differing_fields'] == ['covariance', 'mean', 'score']
    root_main, root_off = lineage['sides']['main'], lineage['sides']['off']
    cm, co = root_main['event4-component40'], root_off['event4-component40']
    assert cm['members'] == co['members'] and cm['predecessors'] == co['predecessors'] == [38, 39]
    support = next(c for c in sides['off'][4]['audit']['components'] if c['component'] == 40)
    assert digest(support['historical_support']) == support['historical_support_sha256']
    clauses = support['historical_support']['clauses']
    checks = []
    for indices, variants in clauses:
        assert variants and all(len(v) == len(indices) for v in variants)
        assert all(0 <= i < len(cm['direct_local_roots']) for i in indices)
        checks.append(dict(indices=indices, alternatives=len(variants),
            main_class_admitted=any(all(cm['direct_local_roots'][i] == v[j]
                for j, i in enumerate(indices)) for v in variants),
            off_class_admitted=any(all(co['direct_local_roots'][i] == v[j]
                for j, i in enumerate(indices)) for v in variants)))
    assert all(c['off_class_admitted'] for c in checks)
    assert not all(c['main_class_admitted'] for c in checks)
    preserved = {}
    for side, root in [('main', root_main), ('off', root_off)]:
        current = root['event4-component40']
        preserved[side] = {}
        for predecessor in [38, 39]:
            old = root['event3-component%d' % predecessor]
            derived = projection(current, old)
            preserved[side][str(predecessor)] = dict(prior_selected_global_roots=old['direct_global_roots'],
                event4_selected_global_root_projection=derived,
                exactly_preserves_previous_selected_history=derived == old['direct_global_roots'])
    assert preserved['main']['39']['exactly_preserves_previous_selected_history']
    assert preserved['off']['39']['exactly_preserves_previous_selected_history']
    assert not preserved['main']['38']['exactly_preserves_previous_selected_history']
    assert preserved['off']['38']['exactly_preserves_previous_selected_history']
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
        kind='fixed0002_lagged_committed_output_difference_with_joint_history_confounding_v1',
        entry=ref(Path(__file__)), source_byte_readback=ref(folder/'source-byte-readback.json'),
        integer_root_lineage=ref(folder/'selected-root-lineage.json'),
        source_events=events, first_committed_payload_difference_event=4,
        event3_same28predictions_negative_result_preserved=True,
        event4_actual_merged_predecessors=[38, 39],
        event4_main_selected_class_excluded_by_logged_off_support=True,
        actual_off_support_clauses_checked=checks,
        selected_history_projections=preserved,
        event3_component39_history_difference_propagates_into_event4_selected_class=True,
        additional_component38_selected_history_also_changes=True,
        event4_current_output_difference_uniquely_attributed_to_event3_component39=False,
        same_complete_prestate_single_event_intervention_proven=False,
        original64node_posterior_or_9D_state_independently_recomputed=False,
        GT_identity_or_FP_FN_quality_gain_evaluated=False,
        prediction_count_difference_is_not_quality_gain=True,
        no_model_replay_or_original_source_modification=True,
        full_F_or_H_or_A_K_accepted=False,
        new_qualified_sequences=0,
        next_evidence_required=['同一完整prestate下分离38/39历史约束的配对干预及原独立数值检查',
            '原预算、合法动作、输入因果性及全部成本保持',
            '独立原生GT指标和FP/FN/身份影响，不能以34对38条数量作优劣判断'])
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(dict(output=str(out), first_output_change=4,
        main_predictions=34, off_predictions=38, changed_common_tracks=2,
        main_rejected_by_off_support=[not c['main_class_admitted'] for c in checks],
        unique_event3_causality_proven=False, GT_quality_gain_proven=False)))


if __name__ == '__main__':
    main()
