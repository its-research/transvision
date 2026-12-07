"""Revalidate saved evidence; classify stored witnesses without running inference."""
import collections
import datetime
import json
from pathlib import Path
import revalidate_stage1_existing_metrics_20261021 as common

ART = common.ART
OUT = Path(__file__).parent
FUSION = ART / 'rbf-stage1-full-fusion-and-independent-discrete-replay-archive-after-admission-20261006T191303791484Z'
PAIR = ART / 'rbf-stage1-full-paired-score-intervention-identification-20261007T100540604898Z'


def verify_bindings(node):
    if isinstance(node, list):
        for child in node:
            verify_bindings(child)
    elif isinstance(node, dict):
        if 'path' in node and 'sha256' in node:
            assert common.digest(node['path']) == node['sha256'], node['path']
            if 'bytes' in node:
                assert Path(node['path']).stat().st_size == node['bytes']
        for k, value in node.items():
            if k.endswith('_sha256') and isinstance(value, str):
                path = node.get(k[:-7])
                if isinstance(path, str) and path.startswith('/Volumes/'):
                    assert common.digest(path) == value, path
            verify_bindings(value)


def main():
    fr = common.read(FUSION / 'independent-readback-receipt.json')
    pr = common.read(PAIR / 'independent-readback-receipt.json')
    normalized = {'task_id': pr['Task_ID'], 'artifacts': dict(pr['registered_artifacts'])}
    normalized['artifacts']['completed-independent-evidence'] = normalized['artifacts'].pop('full-paired-birth-score-counterfactual')
    archives = [common.verify_archive(FUSION / 'independent-cloud-readback-manifest.json',
                                     FUSION / 'independent-cloud-readback-completed-evidence.tar.gz', fr),
                common.verify_archive(PAIR / 'independent-cloud-readback-manifest.json',
                                     PAIR / 'independent-cloud-readback-completed-evidence.tar.gz', normalized)]
    coverage = []
    for directory, filename, gate, campaign_hash_field in [
        ('rbf-stage1-full-sealed-decision-conditional-fusion-numerics-20261006T184812250702Z',
         'full-native-numerical-receipt.json', 'all_full_native_source_component_node_and_conditional_temporal_numerics_passed',
         'all13_conditional_full_fusion_campaign_sha256'),
        ('rbf-stage1-full-independent-discrete-continuous-sealed-association-replay-20261006T190301130932Z',
         'full-native-independent-replay-receipt.json', 'full_independent_global_assignment_and_continuous_state_replay_passed',
         'all13_independent_discrete_continuous_campaign_sha256')]:
        root = ART / directory
        campaign = common.read(root / 'campaign-receipt.json')
        assert common.digest(root / 'campaign-receipt.json') == fr[campaign_hash_field]
        assert {r['run_id'] for r in campaign['results']} == common.EXPECTED
        assert len(campaign['results']) == 13
        for item in campaign['results']:
            run = item['run_id']
            p = root / run / filename
            r = common.read(p)
            assert common.digest(p) == item['receipt_sha256'] and item['exit_code'] == 0
            assert r['run_id'] == run and r[gate] is True and r['counts']['frames'] == 3316
            assert r['mean_atol'] == r['covariance_atol'] == 1e-8 and r['rtol'] == 1e-10
            assert r['original_strict_replay_pass'] is (run != 'M3-seed-2027')
            assert r['causal_error_counterfactual_proven'] is False
            assert common.digest(root / (run + '.plan.json')) == r['plan_sha256']
            if filename == 'full-native-independent-replay-receipt.json':
                assert r['all21_native_sequences'] is True
                assert r['counts']['full_assignment_certificates'] == 3316
                assert r['all_primal_dual_assignment_certificates_checked'] is True
                assert r['sealed_association_outputs_are_inputs'] is True
                assert r['new_neural_model_inference_executed'] is False
                assert r['previous_actual_outputs_used_as_recurrence_inputs'] is False
            else:
                assert r['full_sequences'] == 21
            coverage.append({'run_id': run, 'report': str(p), 'frames': 3316,
                             'original_strict_replay_pass': r['original_strict_replay_pass']})
    binding = common.read(PAIR / 'preexecution-full-paired-score-intervention-binding.json')
    qualifier_binding = common.read(PAIR / 'preexecution-independent-birth-only-counterfactual-qualification.json')
    verify_bindings(binding)
    verify_bindings(qualifier_binding)
    comparison = common.read(PAIR / 'complete-full-paired-score-intervention-identification.json')
    result = common.read(PAIR / 'independent-complete-birth-only-counterfactual-and-observable-error-effect.json')
    assert result['binding_sha256'] == common.digest(PAIR / 'preexecution-independent-birth-only-counterfactual-qualification.json')
    assert result['source_sha256'] == common.digest(qualifier_binding['source'])
    assert comparison['binding_sha256'] == common.digest(PAIR / 'preexecution-full-paired-score-intervention-binding.json')
    assert comparison['source_sha256'] == common.digest(binding['source'])
    assert result['all_three_seed_all3316_frames_fixed_source_pair_weight_and_node_state_control_qualified'] is True
    assert result['GT_used_by_inference'] is False
    assert result['wrong_fusion_or_recovery_causal_effect_qualified'] is False
    assert result['original_M3_2027_failure_and_statistical_exclusion_preserved'] is True
    tol = binding['score_tolerance']
    assert tol == 1e-12
    witnesses = result['first_changed_output_birth_only_witnesses']
    assert len(witnesses) == result['first_changed_output_witness_count'] == 57
    classes = collections.Counter()
    by_seed = {s: collections.Counter() for s in (1337, 2027, 3407)}
    classified = []
    seen = set()
    for w in witnesses:
        identity = (w['seed'], w['sequence_id'])
        assert identity not in seen and w['seed'] in by_seed
        seen.add(identity)
        for flag in ['all_previous_complete_output_states_equal', 'all_current_nonbirth_tracks_equal',
                     'all_current_assignments_equal', 'same_raw_sources_node_states_update_scores',
                     'only_new_birth_acceptance_or_initial_score_differs']:
            assert w[flag] is True
        births = w['changed_births']
        assert births
        acceptance_change = any(not b['M0_birth'] for b in births)
        delta = max(abs(b['weighted_score'] - b['raw_birth_score']) for b in births)
        label = ('birth_acceptance_change' if acceptance_change else
                 'score_difference_above_original_tolerance' if delta > tol else
                 'score_only_within_original_tolerance')
        classes[label] += 1
        by_seed[w['seed']][label] += 1
        classified.append({'seed': w['seed'], 'sequence_id': w['sequence_id'], 'frame_id': w['frame_id'],
                           'category': label, 'maximum_stored_birth_score_delta': delta})
    effects = result['complete_paired_GT_observable_error_effects']
    assert set(effects) == {'1337', '2027', '3407'}
    for seed, e in effects.items():
        c = comparison['counts'][seed]['M0_M4']
        assert c['frames'] == c['source_records_exact'] == 3316
        assert c['source_record_frame_differences'] == c['non_score_node_frame_differences'] == 0
        assert sum(x['count'] for x in e['label_transitions_M0_to_M4']) == e['complete_paired_GT_frame_observations'] == 26648
        assert sum(by_seed[int(seed)].values()) == e['first_output_birth_witness_sequences'] == 19
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    output = {'checked_at': now.isoformat(), 'kind': 'existing_stage1_mechanism_evidence_revalidation',
              'archives': archives, 'full_cohort_report_coverage': coverage,
              'stored_witness_score_tolerance': tol, 'witness_categories': dict(classes),
              'witness_categories_by_seed': {str(k): dict(v) for k, v in by_seed.items()},
              'classified_stored_witnesses': classified, 'paired_GT_frame_observations': 79944,
              'boundary': 'Stored first output differences include within-tolerance score byte differences. Neither score-only class establishes changed discrete decisions. Birth-only conditional evidence does not identify wrong-fusion or recovery effects.',
              'scope': 'Historical reports, original bindings and archived bytes revalidated; no new model or numerical replay. Remote13822-file runtime input trees not freshly read in this audit.',
              'original_M3_strict_failure_preserved': True, 'full_E_complete': False,
              'full_K_complete': False, 'full_A_K_complete': False, 'live_tasks_modified': False,
              'files_read_back': common.READS}
    p = OUT / ('stage1-mechanism-evidence-revalidation-' + now.strftime('%Y%m%dT%H%M%S') + '.json')
    with p.open('x') as f:
        json.dump(output, f, indent=2); f.write('\n')
    print(json.dumps({'record': str(p), 'files': len(common.READS), 'report_count': len(coverage),
                      'witness_categories': dict(classes), 'all_checks_passed': True}), flush=True)


if __name__ == '__main__':
    main()
