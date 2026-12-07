"""Full output/source byte readback without rerunning transforms or matching."""
from pathlib import Path
import datetime
import json
from geometry_common import ref, read, validate_authority

P = Path(__file__).resolve().parent


def main():
    out=P/'GT-geometry-once'
    begin=json.loads((out/'actual-start.json').read_bytes())
    end=json.loads((out/'actual-exit.json').read_bytes())
    assert end['exit_code']==0, 'failed attempt preserved; no retry'
    contract=read(begin['contract'])
    authority=read(begin['authorization'])
    validate_authority(authority,begin['contract']['sha256'],begin['entry']['sha256'])
    assert ref(P/'run_GT_geometry_once.py')==begin['entry']
    for pin in contract['code'].values():
        assert ref(pin['path'])==pin
    inputs=read(contract['inputs'])
    for pin in inputs['assets'].values():
        assert ref(pin['path'])==pin
    names=['actual-start.json','actual-exit.json','legacy-baseline-parity.json','baseline-GT-diagnostic.json','control-GT-diagnostic.json','result.json']
    pins={name:ref(out/name) for name in names}
    baseline=json.loads((out/'baseline-GT-diagnostic.json').read_bytes())
    control=json.loads((out/'control-GT-diagnostic.json').read_bytes())
    parity=json.loads((out/'legacy-baseline-parity.json').read_bytes())
    result=json.loads((out/'result.json').read_bytes())
    assert parity['passed'] and parity['semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert baseline['independent_DP_cardinality_and_exact_cost_agree'] and control['independent_DP_cardinality_and_exact_cost_agree']
    assert result['contract']==begin['contract'] and result['authorization']==begin['authorization']
    assert result['baseline_legacy_parity_passed_before_control']
    assert result['legacy_raw_Car_Truck_Van_Bus50m_and_XY2m_diagnostic_only']
    assert not any(result[k] for k in ('official_native_metrics_or_velocity_truth_or_identity_recovery_gain_proven','formal_full_F_H_I_K_A_K_accepted','new_search_state_model_or_full_sequence_execution'))
    receipt=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_fixed_output_joint_GT_geometry_full_SHA_readback_v1',
                 all6_output_files_full_SHA=pins,contract=begin['contract'],authorization=begin['authorization'],
                 original_legacy_baseline_1e8_reproduced=True,independent_transform_and_exact_assignment_checks=True,
                 changed_output_tracks_ROI=result['changed_output_tracks_ROI'],
                 baseline_summary=result['baseline_summary'],control_summary=result['control_summary'],
                 baseline_match_count=result['baseline_match_count'],control_match_count=result['control_match_count'],same_match_identity_pairs=result['same_match_identity_pairs'],
                 wall_seconds=end['wall_seconds'],CPU_seconds=end['CPU_seconds'],collector=ref(__file__),
                 native_metrics_velocity_truth_or_identity_recovery_gain=False,full_F_H_I_K_A_K_accepted=False)
    with (P/'complete-GT-geometry-readback.json').open('x') as stream:
        json.dump(receipt,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True,path=str(P/'complete-GT-geometry-readback.json'))))


if __name__=='__main__':
    main()
