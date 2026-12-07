"""Isolated prediction export parity control for the pinned CPU geometry."""
import hashlib
import importlib.util
import json

import numpy as np
import torch

from validate_bound_oneway import HERE, SOURCE, WRAPPER, PIN, CONTRACT, OriginalPoseAttestor, sha


def independent(mean, matrix):
    state = torch.tensor(mean, dtype=torch.float32)
    signs = [[x,y,z] for z in (-1,1) for x,y in ((1,-1),(1,1),(-1,1),(-1,-1))]
    local = torch.tensor(signs) * (state[3:6] * 0.5)
    c, s = state[6].cos(), state[6].sin()
    axes = torch.tensor([[c,s,0],[-s,c,0],[0,0,1]])
    rotated = torch.bmm(local[None], axes[None])[0] + state[:3]
    homogeneous = torch.cat([rotated, torch.ones(8,1)], dim=1)
    corners = (torch.tensor(matrix,dtype=torch.float32) @ homogeneous.T.contiguous()[None])[0][:3].T.numpy()
    xy = corners[:,:2]
    def edge(i,j):
        return np.sqrt(np.sum((xy[i]-xy[j])**2))
    length = sum4([edge(i,j) for i,j in [(0,3),(2,1),(4,7),(5,6)]])
    width = sum4([edge(i,j) for i,j in [(0,1),(2,3),(4,5),(6,7)]])
    height = abs(np.mean(corners[4:,2]-corners[:4,2]))
    x,y,z = corners[[0,3,5,6]].mean(axis=0)
    yaw = sum4([np.arctan2(*(xy[i]-xy[j])[::-1]) for i,j in [(1,2),(0,3),(5,6),(4,7)]])
    return corners, np.array([height,width,length,x,z,y,yaw], dtype=np.float32)


def sum4(values):
    a,b,c,d = values
    return (a+b+c+d)*np.float32(0.25)


def main():
    torch.set_num_threads(1)
    assert sha(WRAPPER)=='062a896f1597c3257eafb321bcb625df2144690b52cdd92febf08252269ea7da'
    spec = importlib.util.spec_from_file_location('pinned_export', WRAPPER)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    world, export = wrapper.load_geometry(SOURCE)
    att = OriginalPoseAttestor(HERE/'source-pins.json', PIN)
    fixture = json.loads((HERE/'bound-oneway-corner-validation.json').read_text())
    # Relocate a non-square real box to a fixed ego-relative position for each pose.
    for key, row in att.records.items():
        matrix = att.require_record(row,contract=CONTRACT)
        mean = fixture['mean'].copy()
        forward = np.array(att.forward[key]['source_to_world'])
        mean[:3] = (forward @ [10.,-7.,2.,1.])[:3].tolist()
        check(mean,matrix,world,export)
    matrix = att.require_record(att.records[fixture['sequence'],fixture['frame']],contract=CONTRACT)
    corners, box = check(fixture['mean'],matrix,world,export)
    assert corners[fixture['corner'],0] == fixture['observed']
    assert np.array_equal(box,fixture['native_box'])
    assert not np.array_equal(corners,independent(fixture['mean'],np.linalg.inv(matrix))[0])
    assert not np.array_equal(box,box[[0,1,2,3,5,4,6]])
    qualified = HERE.parent/'V2V-qualified-native-evaluation-inputs-20261027/qualified-five-frame-bindings-once'
    bindings = json.loads((qualified/'evaluation-input-identity-and-gaps.json').read_text())
    index = qualified/'frame-bindings.jsonl'
    assert sha(index) == bindings['frames_file']['sha256']
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    objects = frames = 0
    for case in bindings['qualified_cases']:
        with open(case['predictions']['path'],'rb') as predictions:
            for row in (r for r in rows if r['sequence_id']==case['sequence_id']):
                line = predictions.readline()
                assert hashlib.sha256(line).hexdigest()==row['prediction_line_sha256']
                matrix = att.require_record(att.records[row['sequence_id'],row['frame_key']],contract=CONTRACT)
                for obj in json.loads(line)['predictions']:
                    check(obj['mean'],matrix,world,export)
                    objects += 1
                frames += 1
            assert not predictions.read(1)
    assert frames==783 and objects==217879 and att.recheck_sources()
    result = dict(source=wrapper.geometry_evidence(SOURCE), torch=torch.__version__,
                  qualified_frames=frames, qualified_objects=objects, binding_sha256=sha(index),
                  numpy=np.__version__, pose_pin=PIN, entry_sha256=sha(__file__),
                  synthetic_pose_controls=len(att.records), real_counterexample_pass=True,
                  real_input_line_sha256=fixture['prediction_line_sha256'], real_native_box=box.tolist(),
                  comparison='exact float32 corners and all seven native box fields',
                  negative_controls=['inverse direction','native y/z swap'], full_predictions_accepted=False)
    (HERE/'prediction-precision-control.json').write_text(json.dumps(result,indent=2)+'\n')


def check(mean,matrix,world,export):
    reference, box = independent(mean,matrix)
    actual = world(mean,matrix)
    np.testing.assert_array_equal(reference,actual[0])
    np.testing.assert_array_equal(box,export(actual,True)[0])
    return reference, box


if __name__=='__main__':
    main()
