"""Create-once full official-test world-BEV GT adapter, separately bound from native IoU."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('/Users/lbin/transvision')
RECORDS = ROOT / 'docs/recover-before-fuse/resource-cost-independent-20261011'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('create-once output required')
    qualification = json.loads((RECORDS/'V2V-full-official-test-GT-parent-revalidation-current.json').read_bytes())
    source = Path(qualification['output_workspace_entry']).resolve()
    assert sha(source/'manifest.json') == qualification['manifest_sha256']
    manifest = json.loads((source/'manifest.json').read_bytes())
    assert sha(source/'frames.jsonl') == manifest['frames_sha256']
    admission = ROOT/'docs/recover-before-fuse/v2v-full-replay-inputs-20261011/official_test-seed1337-nominal-admission.json'
    projection = json.loads(admission.read_bytes())['projection']
    assert sha(projection['path']) == projection['sha256']
    poses = {}
    for line in open(projection['path']):
        row = json.loads(line)
        if row['is_ego']:
            key = (row['sequence_id'], row['frame_key'])
            assert key not in poses
            poses[key] = np.asarray(row['source_to_world'], dtype=float)
    schedule = ROOT/'docs/recover-before-fuse/v2v-full-replay-inputs-20261011/official_test-seed1337-delay0us-candidate.jsonl'
    times = {}
    for line in schedule.open():
        row = json.loads(line); key = (row['sequence_id'], row['frame_id'])
        assert key not in times
        times[key] = row['reference_us']
    oracle = Path('/private/tmp/rbf-full-train-gt-oracle-20261011/box_utils.py')
    assert sha(oracle) == '961914a1291f57e86d9a7416e7318a3e911f0de8fb98a0c4492e2a9d5785de86'
    node = next(x for x in ast.parse(oracle.read_bytes()).body if isinstance(x, ast.FunctionDef) and x.name == 'corner_to_center')
    namespace = {'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(oracle),'exec'),namespace)
    output.mkdir(parents=True)
    seen = set(); count = 0; digest = hashlib.sha256()
    with (output/'ground_truth.jsonl').open('wb') as target:
        for line in (source/'frames.jsonl').open():
            frame = json.loads(line); key = (frame['sequence_id'],frame['frame_key'])
            assert key not in seen and times[key] == frame['frame_ordinal']*100000
            seen.add(key); t = poses[key]; objects = []
            for obj in frame['objects']:
                world = np.asarray(obj['corners_ego']) @ t[:3,:3].T + t[:3,3]
                box = namespace['corner_to_center'](world[None],order='lwh')[0]
                assert np.isfinite(box).all() and (box[3:6]>0).all()
                objects.append({'track_id':str(obj['track_id']),'class_label':'vehicle','raw_class':obj['raw_class'],'mean':box.tolist()+[0.,0.]})
                count += 1
            row = dict(sequence_id=key[0],frame_id=key[1],box_reference_timestamp_us=times[key],ego_translation_world=t[:3,3].tolist(),source_to_world=t.tolist(),world_to_ego_affine=np.linalg.inv(t).tolist(),objects=objects)
            raw = (json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();digest.update(raw);target.write(raw)
    assert seen == set(poses) == set(times) and len(seen)==1993 and count==31419
    result = dict(kind='rbf_paper_evaluation_gt_v1',fixture=False,frames=len(seen),objects=count,evaluation_protocol=manifest['evaluation_protocol'],native_label_source=manifest['native_label_source'],protocol=dict(dataset='v2v4real',split='official_test',candidates='rbf-all-class-top64-v1',minimum_raw_score=.05,maximum_detections=64,evaluation_class='vehicle'),ground_truth=dict(path='ground_truth.jsonl',sha256=digest.hexdigest()),roi=dict(kind='ego_xy_rectangle',bounds_xy=[-100.,-40.,100.,40.],pose_adapter='original_affine_inverse_v1'),sequence_clusters={sid:sid for sid,_ in sorted(seen)},metric_geometry='world_xy_upright_oriented_BEV',velocity_fields='unused_schema_placeholders_not_measured_velocity',native_AMOTA_AMOTP_evaluation='separate_original_ego_corner_entry_required',parent_GT_manifest_sha256=qualification['manifest_sha256'],projection=projection,schedule=dict(path=str(schedule),sha256=sha(schedule)),builder_sha256=sha(__file__),complete_metric_adapter_qualified=False)
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    assert sha(output/'ground_truth.jsonl') == result['ground_truth']['sha256']
    print(json.dumps(dict(output=str(output),manifest_sha256=sha(output/'manifest.json'),frames=len(seen),objects=count)))
if __name__ == '__main__':
    import sys
    build(sys.argv[1])
