"""Source and wrong-join controls using actual completed reports, no numerics."""
from pathlib import Path
import copy
import json

import join_original_six_scope_reports as join


def main():
    e = join.original
    base, data, pins, reference, target_join = join.load_contract()
    context = join.sequence_context(base, data, reference, '0087')
    receipt_path = join.HERE/'first0087-original-five-scopes-20261029T170831/complete-five-scope-readback.json'
    record = dict(sequence_id='0087', receipt=e.ref(receipt_path))
    receipt, values, _ = join.five_reports(record, context)
    target = e.read_ref(base['target_report'])
    join.cross_scope(target, values, context, reference)
    accepted = ['actual0087_five_receipt_and_cross_scope_identity']
    other_receipts = {
        '0010':join.HERE/'next-eight-five-scope-first-attempts-20261029/sequence0010/complete-five-scope-readback.json',
        '0050':join.HERE/'remaining36-five-scope-first-attempts-20261029/sequence0050/complete-five-scope-readback.json',
    }
    checked_sources = set()
    for sid, path in other_receipts.items():
        ctx = join.sequence_context(base, data, reference, sid)
        join.five_reports(dict(sequence_id=sid, receipt=e.ref(path)), ctx)
        checked_sources.add(ctx['sequence']['source_task'])
        accepted.append('actual'+sid+'_completed_five_receipt')
    assert checked_sources == set(pins['expected']['production_source_counts'])
    def edit(obj, path, value):
        for key in path[:-1]:obj=obj[key]
        obj[path[-1]]=value
    trials = [
        ('wrong_database', 'target', ['database_sha256'], '0'*64),
        ('wrong_archive', 'target', ['archive_sha256'], '0'*64),
        ('wrong_producer', 'target', ['source_task'], 'wrong'),
        ('wrong_sequence', 'target', ['sequence_id'], '0010'),
        ('partial_event_count', 'target', ['events'], 19),
        ('wrong_label_count', 'target', ['numeric', 'labels'], 17306),
        ('looser_target_ATOL', 'target', ['numeric', 'atol'], 1e-7),
        ('looser_state_RTOL', 'values', ['fresh_state', 'rtol'], 1e-7),
        ('looser_factor_ATOL', 'target', ['original_factors', 'atol'], 1e-3),
        ('wrong_factor_rows', 'target', ['original_factors', 'rows'], 441),
        ('wrong_final_model', 'target', ['original_factors', 'reference_binding', 'final_model_sha256'], '0'*64),
        ('wrong_cache', 'values', ['runtime_raw_cache203_context', 'cache_manifest_sha256'], '0'*64),
        ('missing_raw_context_check', 'values', ['runtime_raw_cache203_context', 'all_contexts_bound_to_exact_first_arrival_history'], False),
        ('missing_causal_check', 'values', ['causal', 'no_old_factor_rescore'], False),
        ('missing_trajectory_check', 'target', ['trajectory', 'all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed'], False),
        ('missing_action_check', 'values', ['action', 'own_selected_state_export_verified'], False),
        ('missing_native_stream_check', 'target', ['native_streams', 'all_original_streams_and_commit_chains_verified'], False),
        ('premature_training', 'target', ['priority_training_admitted'], True),
    ]
    rejected = []
    for name, side, path, replacement in trials:
        t, v = copy.deepcopy(target), copy.deepcopy(values)
        edit(t if side=='target' else v, path, replacement)
        try:join.cross_scope(t, v, context, reference)
        except (AssertionError, KeyError):rejected.append(name)
        else:raise AssertionError('incorrect join accepted: '+name)
    for name, rows, expected in [
        ('one_sequence_cannot_admit46', [record], [r['sequence_id'] for r in data['rows']]),
        ('duplicate_sequence', [record,record], ['0087']),
        ('wrong_sequence_set', [dict(record,sequence_id='0010')], ['0087']),
    ]:
        try:join.require_ids(rows, expected)
        except AssertionError:rejected.append(name)
        else:raise AssertionError(name)
    out = join.HERE/'original-six-scope-join-preparation-20261029'
    out.mkdir()
    index = out/'pilot0087-five-index.json'
    e.write(index, dict(reports=[record]))
    e.write(out/'controls.json', dict(at=e.now(), entry=e.ref(join.__file__), controls=e.ref(__file__),
        actual_report_paths_accepted=accepted, actual_production_sources_checked=sorted(checked_sources),
        rejected_wrong_bindings=rejected, rejected_count=len(rejected), pilot_index=e.ref(index),
        original_five_entry_SHA=join.PINS, numerical_oracles_executed=False,
        full46_cohort_validated=False, priority_training_admitted=False))
    print(json.dumps(dict(controls=e.ref(out/'controls.json'), actual_paths_accepted=len(accepted),
        wrong_bindings_rejected=len(rejected), pilot_index=e.ref(index), full46_accepted=False)))


if __name__ == '__main__':main()
