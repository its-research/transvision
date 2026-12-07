"""Reconcile the frozen resource grid with V2V train cohorts and prerequisites."""
from collections import Counter
import json

from audit_native_baseline_inputs import REPO, ROOT, original_path
from prepare_native_train_resource_inputs import AFFINE_READBACK
from read_native_metric_receipt import digest

RECORDS = REPO/'docs/recover-before-fuse/resource-cost-independent-20261011'
GRID = RECORDS/'frozen-grid-candidates'


def main():
    manifest = GRID/'manifest.json'
    grid = json.loads(manifest.read_bytes())
    requirements = RECORDS/'scan-plan-input-contract-current.json'
    contract = json.loads(requirements.read_bytes())
    assert contract['objective_contract']['primary_metric']=='HOTA'
    assert contract['resource_ceiling_user_reply']['numeric_ceiling_authorized'] is False
    train = ROOT/'native-resource-train-input-readback.json'
    proof = json.loads(train.read_bytes())
    assert proof['official_train_only'] is True and proof['protocol']['split']=='train'
    assert proof['events_per_group']==7105 and proof['sequences']==32
    cohorts = proof['groups_by_delay_us']
    assert set(cohorts)=={'0','100000','200000'}
    for seeds in cohorts.values():
        assert set(seeds)=={'1337','2027','3407'}
        assert all(row['gt_manifest']['sha256']==cohorts['0']['1337']['gt_manifest']['sha256']
                   for row in seeds.values())

    candidates = []
    for row in grid['candidates']:
        path = original_path({'path':row['path'],'sha256':row['sha256']})
        configuration = json.loads(path.read_bytes())
        assert configuration['allocation'] in ('bound','fixed')
        assert configuration['state']['expansion_budget']==row['expansion_budget']
        assert configuration['state']['paper_action_budget']==row['paper_action_budget']
        candidates.append(dict(name=path.stem,method=configuration['method'],
            allocation=configuration['allocation'],configuration_sha256=row['sha256'],
            grid_axes=dict(expansions=row['expansion_budget'],actions=row['paper_action_budget'])))
    assert len(candidates)==grid['candidate_count']==36
    identity = ROOT/'native-identity-baseline-input-readback.json'
    peer = json.loads(identity.read_bytes())['groups']
    assert len(peer)==9
    baselines = REPO/'configs/event_track_v2x/paper'
    for method in ('topk','mht'):
        for width in (1,4,16,64):
            path = baselines/f'{method}-k{width}.json'
            configuration = json.loads(path.read_bytes())
            assert configuration['method']==method and configuration['state']['active_limit']==width
            assert configuration['allocation']=='bound'
            pin = digest(path)
            assert all(row['methods'][path.stem]['frozen_configuration_sha256']==pin for row in peer.values())
            candidates.append(dict(name=path.stem,method=method,allocation='bound',
                configuration_sha256=pin,grid_axes=dict(width=width),
                requires_current_solver_runtime_qualification=method=='mht'))
    assert len({c['name'] for c in candidates})==len(candidates)==44
    counts = Counter(row['method'] for row in candidates)
    result = dict(frozen_grid_sha256=digest(manifest),preregistered_objective_contract_sha256=digest(requirements),
        train_input_readback_sha256=digest(train),identity_input_readback_sha256=digest(identity),
        measurement_mode='unconstrained_resource_curves',
        objective='HOTA',deployable_resource_limits_approved=False,
        cohort_count=sum(len(s) for s in cohorts.values()),
        events_per_cohort=proof['events_per_group'],seed_repetitions=3,
        candidate_count=len(candidates),method_counts=dict(sorted(counts.items())),candidates=candidates,
        learned_allocation_grid_requires_more_bindings=True,
        ground_truth_metric_runtime_qualified=proof['gt_prior_metric_adapter_qualified'],
        isolated_worker_contract_verified=False,physical_measurements_started=False)
    result['trials_for_these_fixed_candidates']=result['candidate_count']*result['cohort_count']*result['seed_repetitions']
    if AFFINE_READBACK.is_file():
        affine = json.loads(AFFINE_READBACK.read_bytes())
        evaluator = REPO/'tools/event_track_v2x/evaluate_paper.py'
        assert affine['source_evaluator_sha256']==digest(evaluator)
        assert affine['gt_manifest_sha256']==cohorts['0']['1337']['gt_manifest']['sha256']
        assert affine['gt_payload_sha256']==proof['gt_payload_sha256']
        assert affine['projection_sha256']==proof['gt_projection_sha256']
        assert set(affine['ordered_schedule_sha256'])=={row['schedule']['sha256'] for seeds in cohorts.values() for row in seeds.values()}
        assert affine['roi_decisions_equal'] is True and affine['split']=='train'
        result['ground_truth_affine_readback_sha256'] = digest(AFFINE_READBACK)
    metric_control = ROOT/'native-resource-train-metric-control.json'
    if metric_control.is_file():
        control = json.loads(metric_control.read_bytes())
        assert control['kind']=='v2v_frozen_train_metric_runtime_negative_control_v1'
        assert control['gt_geometry_readback_sha256']==result['ground_truth_affine_readback_sha256']
        assert control['gt_manifest_sha256']==cohorts['0']['1337']['gt_manifest']['sha256']
        assert control['frames']==proof['events_per_group'] and control['sequences']==proof['sequences']
        assert control['aggregate_false_negatives']==proof['gt_objects']
        assert sum(control['per_sequence_false_negatives'].values())==proof['gt_objects']
        assert control['paper_result'] is False and control['real_model_replay_measured'] is False
        for artifact in control['artifacts'].values():
            original_path(artifact)
        result['train_metric_negative_control_sha256'] = digest(metric_control)
    output=ROOT/'native-resource-grid-readback.json'
    tmp=output.with_suffix('.partial')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(output)
    print(output,result['trials_for_these_fixed_candidates'],flush=True)


if __name__=='__main__':
    main()
