"""Independent pose admission trial and a one-way real prediction corner control."""
import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from check_fixed_author_oneway_pose_namespace_fix_once import AUTHOR, definitions, sha
from check_fixed_author_geometry_roundtrip_once import SOURCE, G
from original_pose_attestation import OriginalPoseAttestor, CONTRACT

HERE = Path(__file__).resolve().parent
WRAPPER = HERE.parents[2] / 'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
PIN = '32ff622ab1f40b2a036f2a3036d5f2f399acd22e1723ad0c18e1f5addadb7978'


def pose_control(att, wrapper):
    assert sha(AUTHOR) == '09a5b0f3ce37a95d9d084de2edb5ea2c72263da0cbe965344416e0cb04a89741'
    author = dict(np=np, math=math)
    definitions(AUTHOR, {'x_to_world', 'x1_to_x2'}, author)
    rows = []
    causes = Counter()
    for key, record in att.records.items():
        raw = np.array(att.forward[key]['lidar_pose'])
        assert np.array_equal(raw, att.forward[key]['source_to_world'])
        actual = att.require_record(record, contract=CONTRACT)
        assert np.array_equal(author['x1_to_x2'](np.eye(4), raw), actual)
        def residual(matrix):
            rotation = matrix[:3, :3]
            return float(abs(rotation.T @ rotation - np.eye(3)).max()), float(abs(np.linalg.det(rotation)-1))
        orth, det = residual(actual)
        try:
            wrapper.rigid_transform(record['world_to_ego'])
        except ValueError:
            assert orth > 1e-6 or det > 1e-6
            causes['both' if min(orth, det)>1e-6 else 'orthogonality' if orth>1e-6 else 'determinant'] += 1
            rows.append(dict(sequence=key[0], frame=key[1], original=residual(raw), inverse=[orth, det]))
    record = att.records[(rows[0]['sequence'], rows[0]['frame'])]
    mutants = [dict(record, world_to_ego=np.eye(4).tolist()), dict(record, ego_cav='invalid'),
               dict(record, box_reference_timestamp_us=record['box_reference_timestamp_us']+1)]
    for mutant in mutants:
        try:
            att.require_record(mutant, contract=CONTRACT)
        except ValueError:
            continue
        raise AssertionError('altered record accepted')
    assert len(rows)==354 and att.recheck_sources()
    return dict(frames=len(att.records), pins=PIN, author_sha256=sha(AUTHOR), rejected=rows,
                causes=causes, identity_max=att.inverse_identity_max_abs_error, rejected_controls=len(mutants))


def corner_control(att, wrapper):
    import torch
    torch.set_num_threads(1)
    world, native = wrapper.load_geometry(SOURCE)
    qualified = HERE.parent/'V2V-qualified-native-evaluation-inputs-20261027/qualified-five-frame-bindings-once'
    bindings = json.loads((qualified/'evaluation-input-identity-and-gaps.json').read_bytes())
    assert sha(qualified/'frame-bindings.jsonl') == bindings['frames_file']['sha256']
    manifest = json.loads((G/'manifest.json').read_bytes())
    assert sha(G/'manifest.json') == bindings['GT_manifest']['sha256']
    limit = manifest['oracle_corner_atol_m']
    signs = np.array([[x,y,z] for z in (-1,1) for x,y in [(1,-1),(1,1),(-1,1),(-1,-1)]])
    checked = 0
    for case in bindings['qualified_cases']:
        source = Path(case['predictions']['path'])
        with source.open('rb') as f:
            for row in map(json.loads,(qualified/'frame-bindings.jsonl').read_text().splitlines()):
                if row['sequence_id'] != case['sequence_id']:
                    continue
                line = f.readline()
                assert hashlib.sha256(line).hexdigest() == row['prediction_line_sha256']
                if row['original_pose_passes_unchanged_native_rigid_check']:
                    continue
                key = row['sequence_id'],row['frame_key']
                forward = np.array(att.forward[key]['source_to_world'])
                transform = att.require_record(att.records[key], contract=CONTRACT)
                for obj in json.loads(line)['predictions']:
                    m = np.array(obj['mean'])
                    c,s = math.cos(m[6]), math.sin(m[6])
                    offsets = signs * m[3:6] / 2
                    world64 = offsets @ np.array([[c,s,0],[-s,c,0],[0,0,1]]) + m[:3]
                    expected = np.linalg.solve(forward[:3,:3], (world64-forward[:3,3]).T).T
                    observed = world(m.tolist(),transform)[0]
                    errors = np.abs(expected-observed)
                    checked += 1
                    if errors.max() > limit:
                        idx = np.unravel_index(errors.argmax(),errors.shape)
                        return dict(passed=False, checked=checked, sequence=key[0],frame=key[1],
                                    seed=case['seed'],delay_us=case['delay_us'],track_id=obj['track_id'],
                                    prediction_line_sha256=row['prediction_line_sha256'],mean=m.tolist(),
                                    native_box=native(observed[None,...],True)[0].tolist(),
                                    corner=int(idx[0]),axis='xyz'[idx[1]],expected=float(expected[idx]),
                                    observed=float(observed[idx]),error_m=float(errors[idx]),reference_m=limit,
                                    torch=torch.__version__,geometry=wrapper.geometry_evidence(SOURCE))
    return dict(checked=checked,passed=True,scope='qualified five sequences only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pose','corner'])
    mode = parser.parse_args().mode
    assert sha(WRAPPER)=='062a896f1597c3257eafb321bcb625df2144690b52cdd92febf08252269ea7da'
    spec = importlib.util.spec_from_file_location('native_wrapper',WRAPPER)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    att = OriginalPoseAttestor(HERE/'source-pins.json',PIN)
    result = (pose_control if mode=='pose' else corner_control)(att,wrapper)
    (HERE/f'bound-oneway-{mode}-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('rejected','geometry','mean','native_box')})
