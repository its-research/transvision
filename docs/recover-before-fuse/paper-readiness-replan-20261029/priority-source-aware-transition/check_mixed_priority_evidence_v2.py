"""Actual-evidence and tampering controls; no numerical or training execution."""
from pathlib import Path
import copy
import json

import join_mixed_priority_evidence_v2 as gate


def edit(value, path, replacement):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = replacement


def main():
    output = gate.HERE/'mixed-input-evidence-preparation-v2-20261029'
    output.mkdir(exist_ok=False)
    gate.save(output/'prior-software-controls.json', dict(prior_controls=gate.ref(gate.HERE/'mixed-input-evidence-preparation-20261029/controls-and-readiness.json'), change='Require exact current verifier source counts and recheck source bytes after joining.'))
    context = gate.load_context()
    proof_ref = gate.ref(gate.PILOT_JOIN)
    proof = gate.read_ref(proof_ref)
    gate.validate_main(context['main'], context['byte'], context['prerequisite'], context['data'], context['audit'])
    gate.require_coverage(proof, context['data'], False)
    joined = proof['sequences'][0]
    original = next(r for r in context['data']['rows'] if r['sequence_id']=='0087')
    saved = next(r for r in context['sealed']['sequences'] if r['sequence']=='0087')
    serial = gate.read_ref(gate.ref(saved['serialization_receipt']))
    path = Path(saved['serialization_receipt']).parent/'groups.jsonl'
    group_ref = gate.ref(path)
    row = context['binder'](original, saved, serial, path, group_ref['sha256'])
    target = context['target_join'].transport_receipt(joined['target_record'])
    gate.bind_group(row, target, joined, original)
    rejects = []

    def rejected(name, fn):
        try:
            fn()
        except (ValueError, KeyError, AssertionError):
            rejects.append(name)
        else:
            raise AssertionError('invalid evidence accepted: '+name)

    for name, side, field, replacement in [
        ('wrong_main_seed', 'main', ['seed'], 1337),
        ('wrong_main_task', 'main', ['task_id'], 'wrong'),
        ('wrong_main_model', 'main', ['final_model_sha256'], '0'*64),
        ('wrong_checkpoint', 'byte', ['final_checkpoint_sha256'], '0'*64),
        ('partial_main_events', 'main', ['completed_events'], 7444),
        ('legacy_acceptance_inherited', 'main', ['old_model_full_forest_acceptance_inherited'], True),
        ('looser_main_atol', 'main', ['atol'], 1e-7),
        ('missing_main_context', 'main', ['all_scorer_contexts_bound_to_original_causal_raw_history'], False),
        ('missing_main_full_bytes', 'byte', ['all_registered_bytes_verified'], False),
        ('wrong_prerequisite_acceptance', 'pre', ['main_acceptance_sha256'], '0'*64),
        ('false_prerequisite_scope_claim', 'pre', ['teacher_runtime_or_targets_admitted'], True),
        ('true_identity_optimum_claim', 'main', ['full_model_posterior_optimum_regret_independently_computed'], True),
    ]:
        values = dict(main=copy.deepcopy(context['main']), byte=copy.deepcopy(context['byte']), pre=copy.deepcopy(context['prerequisite']))
        edit(values[side], field, replacement)
        rejected(name, lambda v=values:gate.validate_main(v['main'],v['byte'],v['pre'],context['data'],context['audit']))
    rejected('actual_one_sequence_cannot_admit46', lambda:gate.require_coverage(proof,context['data'],True))
    for name, field, replacement in [
        ('fabricated_full46_flag', ['complete46_six_scope_numeric_coverage'], True),
        ('looser_semantic_tolerance', ['semantic_ATOL_RTOL'], [1e-7,1e-7]),
        ('looser_factor_tolerance', ['factor_ATOL_RTOL'], [1e-3,1e-3]),
        ('relabelled_report_header', ['original_report_headers_rewritten'], True),
        ('premature_training_flag', ['priority_training_admitted'], True),
        ('incorrect_total_labels', ['totals','labels'], 17306),
        ('wrong_join_source', ['entry','sha256'], '0'*64),
        ('missing_scope', ['all_six_scopes_complete_for_reported_sequences'], False),
    ]:
        changed = copy.deepcopy(proof)
        edit(changed,field,replacement)
        rejected(name,lambda v=changed:gate.require_coverage(v,context['data'],False))
    for name, side, field, replacement in [
        ('wrong_group_sequence','row',['sequence_id'],'0010'),
        ('wrong_group_producer','row',['source_task'],'75f081a82a3a4d4eb115437c2e27e69c'),
        ('wrong_group_archive','row',['archive_sha256'],'0'*64),
        ('partial_group_events','row',['events'],19),
        ('partial_groups','row',['groups'],2246),
        ('partial_group_labels','row',['labels'],17306),
        ('wrong_target_database','target',['database_sha256'],'0'*64),
        ('wrong_target_factor_count','target',['original_factors','rows'],441),
        ('missing_per_database_numeric_join','joined',['six_scopes_numerically_joined_for_this_exact_database'],False),
        ('source_format_mislabelled_as_training','row',['priority_training_admitted'],True),
    ]:
        values = dict(row=copy.deepcopy(row), target=copy.deepcopy(target), joined=copy.deepcopy(joined))
        edit(values[side],field,replacement)
        rejected(name,lambda v=values:gate.bind_group(v['row'],v['target'],v['joined'],original))
    rejected('original_group_SHA_binding',lambda:context['binder'](original,saved,serial,path,'0'*64))
    altered = output/'deliberately-altered-evidence.json'
    altered.write_text('{"not_the_original_evidence":true}\n')
    bad_ref = dict(proof_ref,path=str(altered))
    rejected('altered_evidence_file_bytes',lambda:gate.read_ref(bad_ref))
    actual_targets = [joined['target_record']]
    gate.require_target_protocols(actual_targets, False)
    rejected('pilot_verifier_cannot_admit46', lambda:gate.require_target_protocols(actual_targets, True))
    wrong = [dict(actual_targets[0], protocol='original_a100')]
    rejected('stopped_legacy_verifier_cannot_substitute', lambda:gate.require_target_protocols(wrong, False))
    wrong_sid = [dict(actual_targets[0], sequence_id='0010')]
    rejected('0087_verifier_cannot_cover_other_sequence', lambda:gate.require_target_protocols(wrong_sid, False))
    result = gate.run(context, proof_ref, output/'actual0087', False)
    assert result['totals'] == dict(sequences=1,events=20,groups=2247,labels=17307,factor_rows=442)
    assert result['complete46_input_evidence_joined'] is result['priority_training_admitted'] is False
    assert result['model_or_numerical_oracle_executed'] is result['training_manifest_created'] is False
    report = output/'controls-and-readiness.json'
    gate.save(report,dict(kind='mixed_priority_actual_evidence_boundary_controls_v1',
        entry=gate.ref(gate.__file__), controls=gate.ref(__file__),
        actual0087_evidence=gate.ref(output/'actual0087/mixed-input-evidence-prerequisite.json'),
        actual_main_and_byte_and_prerequisite_SHA_verified=True,
        actual_producer_source_files_rechecked=260, actual0087_group_bytes_rechecked=group_ref,
        negative_controls_rejected=rejects, rejection_count=len(rejects),
        original_target_assertions_rechecked=30, full46_real_positive_evidence_available=False,
        original48_full_consumer_conditions_executed=False,
        legacy_consumer_unchanged_and_still_incompatible=True,
        model_or_numeric_oracle_executed=False, new_numeric_acceptance=False,
        priority_training_admitted=False, full_A_K_complete=False))
    print(json.dumps(dict(report=gate.ref(report),negative_controls=len(rejects),priority_training_admitted=False)))


if __name__ == '__main__':
    main()
