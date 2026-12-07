"""Frozen legacy XY diagnostic plus an independent exact matching check."""
from pathlib import Path
from fractions import Fraction
import ast
import hashlib
import importlib.util
import json
import math
import numpy as np


def ref(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    before = path.stat()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    after = path.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
    return dict(path=str(path), bytes=before.st_size, sha256=h.hexdigest())


def read(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())


def frozen_functions(root):
    # Compile only the exact existing transform definition; do not execute the
    # old script's imports, CLI or main body.
    tree = ast.parse((root / 'audit_rbf_positive_recovery_gt.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'transform')
    env = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-transform>', 'exec'), env)
    path = root / 'audit_rbf_recovery_xy_flow.py'
    spec = importlib.util.spec_from_file_location('frozen_GT_XY_flow', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return env['transform'], module.solve


def independent_assignment(matrix):
    """Subset DP: maximize cardinality, then minimize exact binary-float cost."""
    n = len(matrix)
    m = len(matrix[0]) if n else 0
    if any(len(row) != m for row in matrix):
        raise ValueError('ragged matrix')
    if min(n, m) > 12:
        raise ValueError('not this bounded diagnostic cohort')
    if n < m:
        matrix = [[matrix[i][j] for i in range(n)] for j in range(m)]
        n, m = m, n
    dp = {0: Fraction(0)}
    for row in matrix:
        new = dict(dp)
        for mask, cost in dp.items():
            for j, distance in enumerate(row):
                if not math.isfinite(distance) or distance < 0:
                    raise ValueError('invalid distance')
                if distance < 2 and not mask & (1 << j):
                    target = mask | (1 << j)
                    value = cost + Fraction(distance)
                    if target not in new or value < new[target]:
                        new[target] = value
        dp = new
    cardinality = max(mask.bit_count() for mask in dp)
    return cardinality, min(cost for mask, cost in dp.items() if mask.bit_count() == cardinality)


def pose(value):
    value = value.get('transform', value)
    r = np.asarray(value['rotation'], dtype=np.float64)
    t = np.asarray(value['translation'], dtype=np.float64)
    assert r.shape == (3, 3) and t.shape == (3, 1)
    assert np.isfinite(r).all() and np.isfinite(t).all()
    return value, r, t[:, 0]


def analyze(predictions, labels, lidar, world, reference, transform, solve):
    lidar, lr, lt = pose(lidar)
    world, wr, wt = pose(world)
    ids = [r['track_id'] for r in labels]
    assert len(ids) == len(set(ids))
    assert all(int(r['veh_pointcloud_timestamp']) == reference for r in labels)
    gt = []
    max_transform_error = 0.0
    for row in labels:
        # Exact legacy diagnostic mapping; not a new native class policy.
        if row['type'] not in ('Car', 'Truck', 'Van', 'Bus'):
            continue
        xyz = [float(row['3d_location'][k]) for k in ('x', 'y', 'z')]
        assert all(math.isfinite(x) for x in xyz)
        direct = np.asarray(transform(world, transform(lidar, xyz)), dtype=np.float64)
        independent = wr @ (lr @ np.asarray(xyz) + lt) + wt
        assert np.allclose(direct, independent, atol=1e-8, rtol=1e-8)
        max_transform_error = max(max_transform_error, float(np.max(abs(direct-independent))))
        if math.hypot(direct[0]-wt[0], direct[1]-wt[1]) < 50:
            gt.append((row['track_id'], direct))
    selected = []
    roi = []
    assert len({r['track_id'] for r in predictions}) == len(predictions)
    for row in predictions:
        mean = np.asarray(row['mean'], dtype=np.float64)
        assert mean.shape == (9,) and np.isfinite(mean).all()
        distance = math.hypot(mean[0]-wt[0], mean[1]-wt[1])
        inside = row['class_label'] == 'car' and distance < 50
        roi.append(dict(track_id=row['track_id'], class_label=row['class_label'], ego_XY_distance_m=distance, in_legacy_car50m_ROI=inside))
        if inside:
            selected.append(row)
    matrix = [[math.hypot(r['mean'][0]-xyz[0], r['mean'][1]-xyz[1]) for _,xyz in gt] for r in selected]
    total, pairs = solve(matrix)
    cardinality, exact_cost = independent_assignment(matrix)
    assert cardinality == len(pairs)
    assert sum((Fraction(d) for _,_,d in pairs), Fraction(0)) == exact_cost
    assert len({i for i,_,_ in pairs}) == len({j for _,j,_ in pairs}) == len(pairs)
    assert all(0 <= d < 2 for _,_,d in pairs)
    pi = {i for i,_,_ in pairs}
    gi = {j for _,j,_ in pairs}
    return dict(ROI_prediction_count=len(selected), ROI_GT_count=len(gt), distance_sum_m=total,
                matches=[dict(prediction_id=selected[i]['track_id'], GT_id=gt[j][0], distance_m=d) for i,j,d in pairs],
                unmatched_predictions=[r['track_id'] for i,r in enumerate(selected) if i not in pi],
                unmatched_GT=[tid for j,(tid,_) in enumerate(gt) if j not in gi],
                all_original_track_ROI_status=roi,
                independent_DP_cardinality_and_exact_cost_agree=True,
                maximum_original_vs_independent_transform_error=max_transform_error)


def compare_legacy(got, expected):
    for key in ('ROI_prediction_count','ROI_GT_count','unmatched_predictions','unmatched_GT'):
        assert got[key] == expected[key], key
    assert math.isclose(got['distance_sum_m'], expected['distance_sum_m'], abs_tol=1e-8, rel_tol=1e-8)
    a = {(r['prediction_id'],r['GT_id']):r['distance_m'] for r in got['matches']}
    b = {(r['prediction_id'],r['GT_id']):r['distance_m'] for r in expected['matches']}
    assert set(a) == set(b)
    assert all(math.isclose(a[k], b[k], abs_tol=1e-8, rel_tol=1e-8) for k in a)


def validate_authority(value, contract_sha, entry_sha):
    assert value['approved'] is True and value['direct_human_reply_received'] is True
    assert value['scope'] == 'F0080_event10_fixed_outputs_joint_GT_geometry_diagnostic_once'
    assert value['contract_SHA'] == contract_sha and value['entry_SHA'] == entry_sha
    assert value['attempts'] == 1 and value['seed'] == 1337 and value['sequence'] == '0080' and value['event'] == 10
    assert value['semantic_ATOL_RTOL'] == [1e-8,1e-8]
    for key in ('legacy_baseline_first','only_existing_fixed24_outputs','no_search_state_model_or_full_sequence_execution',
                'legacy_car_family50m_strict2m_diagnostic_only','no_new_resource_caps_or_GPU_masks','preserve_existing_tasks_and_failed_results'):
        assert value[key] is True
    assert value['automatic_retry'] is False
