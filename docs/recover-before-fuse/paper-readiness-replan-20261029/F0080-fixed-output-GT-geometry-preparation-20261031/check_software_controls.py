"""Synthetic-only geometry/matching and fail-closed authorization controls."""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import math
from fractions import Fraction
from geometry_common import analyze, compare_legacy, frozen_functions, independent_assignment, validate_authority

P=Path(__file__).resolve().parent


def main():
    assert not (P/'GT-geometry-once').exists()
    transform,solve=frozen_functions(P/'frozen')
    checks=[]
    matrices=[[],[[]],[[2.0]],[[1.999999]],[[.2,.4],[.3,2.4]],[[.1,.2],[.2,1.9]],[[0.,0.],[0.,0.]],[[1.,.2,.5]],[[3.]],[[.1,.3],[.3,.2]]]
    for i,matrix in enumerate(matrices):
        _,pairs=solve(matrix)
        count,cost=independent_assignment(matrix)
        assert len(pairs)==count and sum((Fraction(d) for _,_,d in pairs),Fraction(0))==cost
        checks.append('synthetic_exact_assignment_'+str(i))
    for name,matrix in [('negative',[[-1.]]),('NaN',[[math.nan]]),('ragged',[[1.],[1.,2.]])]:
        for reader in [solve,independent_assignment]:
            try:reader(matrix)
            except (ValueError,AssertionError):pass
            else:raise AssertionError(name)
        checks.append('both_reject_'+name)
    pose=dict(rotation=[[1,0,0],[0,1,0],[0,0,1]],translation=[[0],[0],[0]])
    labels=[dict(track_id='syntheticGT',type='Car',veh_pointcloud_timestamp=100,**{'3d_location':dict(x=1,y=2,z=3)})]
    predictions=[dict(track_id='syntheticPrediction',class_label='car',mean=[1,2,3,4,2,1,0,0,0])]
    result=analyze(predictions,labels,pose,pose,100,transform,solve)
    assert result['ROI_prediction_count']==result['ROI_GT_count']==len(result['matches'])==1
    assert result['distance_sum_m']==0 and result['maximum_original_vs_independent_transform_error']==0
    compare_legacy(result,result);checks.append('synthetic_identity_transform_and_original_baseline_parity')
    rotated=dict(rotation=[[0,-1,0],[1,0,0],[0,0,1]],translation=[[10],[20],[30]])
    result2=analyze(predictions,labels,pose,rotated,100,transform,solve)
    assert result2['maximum_original_vs_independent_transform_error']==0
    checks.append('synthetic_rotated_translated_original_vs_independent_transform')
    outside=copy.deepcopy(predictions);outside[0]['mean'][0:2]=[50,0]
    assert analyze(outside,labels,pose,pose,100,transform,solve)['ROI_prediction_count']==0
    checks.append('exact50m_boundary_excluded')
    bad=copy.deepcopy(labels);bad[0]['veh_pointcloud_timestamp']=101
    try:analyze(predictions,bad,pose,pose,100,transform,solve)
    except AssertionError:checks.append('wrong_GT_reference_time_rejected')
    else:raise AssertionError('time gate')
    try:analyze(predictions,labels+labels,pose,pose,100,transform,solve)
    except AssertionError:checks.append('duplicate_GT_identity_rejected')
    else:raise AssertionError('GT duplicate')
    bad_result=copy.deepcopy(result);bad_result['distance_sum_m']=1.
    try:compare_legacy(bad_result,result)
    except AssertionError:checks.append('legacy_baseline_numeric_change_rejected')
    else:raise AssertionError('baseline mismatch')
    authority=dict(approved=True,direct_human_reply_received=True,scope='F0080_event10_fixed_outputs_joint_GT_geometry_diagnostic_once',contract_SHA='synthetic-only',entry_SHA='synthetic-entry-only',attempts=1,seed=1337,sequence='0080',event=10,semantic_ATOL_RTOL=[1e-8,1e-8],legacy_baseline_first=True,only_existing_fixed24_outputs=True,no_search_state_model_or_full_sequence_execution=True,legacy_car_family50m_strict2m_diagnostic_only=True,no_new_resource_caps_or_GPU_masks=True,preserve_existing_tasks_and_failed_results=True,automatic_retry=False)
    validate_authority(authority,'synthetic-only','synthetic-entry-only');checks.append('in_memory_synthetic_authority_only')
    for key,value in authority.items():
        bad=copy.deepcopy(authority)
        bad[key]=not value if type(value) is bool else 'wrong'
        try:validate_authority(bad,'synthetic-only','synthetic-entry-only')
        except (AssertionError,TypeError):checks.append('rejected_authority_'+key)
        else:raise AssertionError(key)
    receipt=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='fixed_output_GT_diagnostic_synthetic_software_controls_v1',passed=len(checks),checks=checks,real_GT_labels_or_pose_objects_not_loaded=True,real_diagnostic_or_state_or_model_or_search_not_executed=True,synthetic_authority_not_written=True,real_attempt_directory_absent=not (P/'GT-geometry-once').exists())
    with (P/'software-controls.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=len(checks),real_GT_execution=False)))


if __name__=='__main__':main()
