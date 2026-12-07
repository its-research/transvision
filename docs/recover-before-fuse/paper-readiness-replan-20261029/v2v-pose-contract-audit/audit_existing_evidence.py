"""Read-only source/report audit; no matrix, model, converter or metric run.

This joins already preserved diagnostics and inspects frozen source syntax. It
does not grant a new pose contract or repeat a failed numerical experiment.
"""
from pathlib import Path
import ast
import datetime
import hashlib
import json
from zoneinfo import ZoneInfo

P = Path(__file__).resolve().parent
ROOT = P.parents[3]
BASE = Path('/Volumes/Data/test/recover-before-fuse')
POSE = ROOT/'docs/recover-before-fuse/V2V-original-pose-attestation-candidate-20261027'
SOURCE = BASE/'artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference'
FILES = {
    'wrapper': (ROOT/'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py',
                '062a896f1597c3257eafb321bcb625df2144690b52cdd92febf08252269ea7da'),
    'input': (BASE/'artifacts/v2v4real-native-official-test-vehicle-GT-native-identity-fix-v3-20261005/source-snapshot/v2v4real_inputs.py',
              'fe1f93d037d40706936711a2be8c8f4d6446ebe2527ee1e2f11fb4835e7c9133'),
    'transform': (BASE/'artifacts/v2v4real-vehicle-gt-calibration-raw-cache-code-v1-20261005/fixed-reference/rbf-vehicle-gt-oracle-pinned-20261005/transformation_utils.py',
                  '09a5b0f3ce37a95d9d084de2edb5ea2c72263da0cbe965344416e0cb04a89741'),
    'box': (SOURCE/'V2V4Real/opencood/utils/box_utils.py',
            '961914a1291f57e86d9a7416e7318a3e911f0de8fb98a0c4492e2a9d5785de86'),
    'common': (SOURCE/'V2V4Real/opencood/utils/common_utils.py',
               '12d89510b0e8f2c29def3b2cf1963ae790e226fa056d8d7cc0b0f70cd9d5be21'),
    'export': (SOURCE/'V2V4Real/opencood/tools/inference.py',
               '1a3c3b6c9afda4d66edcda9a9df790114376e39933fd960abb0551703cf623e5'),
    'locked_inverse': (POSE/'historical-locked-inverse-result.json',
                       'd1af0f6857cfa22d175eeba415f87c7429b69e20023f17b5c0f264dddd018919'),
    'extra_roundtrip': (POSE/'fixed-author-GT-geometry-roundtrip-once.json',
                        'ebdafa53e3596d2287e16929bc4b2f16c8675495f4821b5f5899aa7041c21a99'),
    'attestation': (POSE/'source-attestation-controls-once.json', None),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def func(tree, name):
    rows = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(rows) == 1, name
    return rows[0]


def field(tree, name):
    rows = [n.value for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(rows) == 1, name
    return ast.literal_eval(rows[0])


def source_record(name, tree, source):
    node = func(tree, name)
    segment = ast.get_source_segment(source, node)
    calls = sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)})
    return {'name': name, 'line': node.lineno, 'end_line': node.end_lineno,
            'source_segment_sha256': hashlib.sha256(segment.encode()).hexdigest(),
            'calls': calls, 'source_segment': segment}


def indexed(rows):
    result = {}
    for row in rows:
        key = row['sequence_id'], row['frame_key']
        assert key not in result
        result[key] = row
    assert len(result) == 1993
    return result


def main():
    assert not (P/'source-contract-and-diagnostic-join.json').exists()
    readback = {}
    for role, (path, expected) in FILES.items():
        digest = sha(path)
        if expected is not None:
            assert digest == expected, role
        readback[role] = {'path': str(path), 'bytes': path.stat().st_size,
                          'sha256': digest, 'pre_registered_SHA_asserted': expected is not None}
    sources = {k: p.read_text() for k, (p, _) in FILES.items() if p.suffix == '.py'}
    trees = {k: ast.parse(v) for k, v in sources.items()}
    expected_geo = {str(FILES[k][0].relative_to(SOURCE)): FILES[k][1]
                    for k in ('box', 'common', 'export')}
    assert field(trees['wrapper'], 'GEOMETRY_HASHES') == expected_geo
    assert field(trees['input'], 'MATRIX_RIGID_ATOL') == 1e-5
    functions = {role: [source_record(name, trees[role], sources[role]) for name in names]
                 for role, names in {
                     'input': ['pose_to_world'], 'transform': ['x1_to_x2'],
                     'box': ['project_box3d', 'boxes_to_corners_3d', 'corner_to_center'],
                     'common': ['check_numpy_to_torch'],
                     'wrapper': ['rigid_transform', 'load_geometry'],
                 }.items()}
    project_calls = set(functions['box'][0]['calls'])
    assert 'torch.matmul' in project_calls
    assert not project_calls.intersection({'np.linalg.inv', 'np.linalg.svd', 'np.allclose', 'np.isclose'})
    assert 'torch.from_numpy(x).float()' in functions['common'][0]['source_segment']
    inv = func(trees['transform'], 'x1_to_x2')
    assert 'np.linalg.inv(x2)' in ast.unparse(inv) and 'np.dot(world_to_x2, x1)' in ast.unparse(inv)
    loader = func(trees['wrapper'], 'load_geometry')
    inner = {n.name: n for n in loader.body if isinstance(n, ast.FunctionDef)}
    assert set(inner) == {'definitions', 'native', 'world'}
    world_calls = [ast.unparse(n.func) for n in ast.walk(inner['world']) if isinstance(n, ast.Call)]
    assert world_calls.count("boxes['project_box3d']") == 1
    assert world_calls.count("boxes['boxes_to_corners_3d']") == 1
    assert not any('inv' in c or 'svd' in c or 'rigid' in c for c in world_calls)
    exporter_blocks = {}
    for name in ('transform_and_save_detection_to_ab3dmot_format',
                 'transform_and_save_tracking_label_to_ab3dmot_format'):
        n = func(trees['export'], name)
        selected = sorted((a for a in ast.walk(n) if isinstance(a, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'boxes_3d' for t in a.targets)),
                          key=lambda a: a.lineno)
        assert len(selected) == 3
        exporter_blocks[name] = [dict(line=a.lineno, code=ast.get_source_segment(sources['export'], a))
                                 for a in selected]
    locked = json.loads(FILES['locked_inverse'][0].read_bytes())
    roundtrip = json.loads(FILES['extra_roundtrip'][0].read_bytes())
    assert locked['frames'] == roundtrip['frames'] == 1993
    assert all(v == 0 for v in locked['nonexact_counts'].values())
    left, right = indexed(locked['frame_rows']), indexed(roundtrip['frame_rows'])
    assert set(left) == set(right)
    cells = {}
    for key in sorted(left):
        l, r = left[key], right[key]
        for name in ('direct_vs_saved', 'author_vs_direct', 'author_vs_saved'):
            assert l[name] == {'exact': True, 'max_abs_error': 0.0}
        category = ('rigid_rejected' if l['original_generic_gate_rejects'] else 'rigid_accepted')
        category += '__' + ('extra_roundtrip_has_corner_failures'
                           if r['corner_objects_exceed_original_GT_oracle_ATOL'] else 'extra_roundtrip_no_corner_failures')
        bucket = cells.setdefault(category, dict(frames=0, objects=0, objects_over_original_corner_ATOL=0))
        bucket['frames'] += 1
        bucket['objects'] += r['objects']
        bucket['objects_over_original_corner_ATOL'] += r['corner_objects_exceed_original_GT_oracle_ATOL']
    assert sum(x['frames'] for x in cells.values()) == 1993
    assert sum(x['objects'] for x in cells.values()) == 31419
    assert sum(x['objects_over_original_corner_ATOL'] for x in cells.values()) == 22627
    assert sum(x['frames'] for k,x in cells.items() if k.startswith('rigid_rejected')) == 354
    for role, (path, _) in FILES.items():
        assert sha(path) == readback[role]['sha256'], 'source changed: '+role
    result = dict(
        at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        kind='existing_source_and_diagnostic_contract_audit_no_numerical_execution_v1',
        entry_sha256=sha(__file__), source_full_SHA_readback=readback,
        frozen_source_functions=functions, exact_author_export_assignments=exporter_blocks,
        original_input_matrix_rotation_ATOL=1e-5,
        current_generic_inverse_rotation_ATOL=1e-6,
        current_generic_homogeneous_row_ATOL=1e-10,
        preserved_source_identity_frames=1993, preserved_generic_rejections=354,
        existing_extra_roundtrip_diagnostic_crosstab=cells,
        interpretation=[
            'The existing raw-source parser and later generic inverse-pose predicate have different predeclared tolerances. This audit changes neither.',
            'The pinned matrix route in x1_to_x2 uses inverse then dot without orthogonalization; project_box3d uses original float32 conversion and matrix multiplication.',
            'The converter prediction geometry contains one project_box3d call. GT native export has no added ego-world-ego roundtrip.',
            'The joined extra-roundtrip failures and generic-rigid rejections are distinct checks; neither is a completed actual one-way prediction conversion qualification.',
            'Exact source identity does not assert that the original matrices are proper rigid transforms under the unchanged generic predicate.',
        ],
        remaining_gates=[
            'Review an explicit original-source representation contract before any converter integration; retain the existing generic predicate as a separate unchanged route.',
            'Bind raw calibration/projection/sidecars/mapping and restored numerical environment; reject one-ULP, identity, clock, ego, coverage and source changes.',
            'Qualify the actual single-direction world-box/GT export against separately loaded frozen author definitions, with exact dtype, array layout, angle and identity handling.',
            'Use all 1993 official-test frames and qualified prediction units; first 783 frames cannot admit the full cohort or metrics.',
            'Retain all original negative results; do not use this source audit to restart a failed experiment or change any numerical tolerance.',
        ],
        numerical_frames_executed=0, models_executed=0, native_metrics_executed=False,
        converter_modified=False, matrices_modified=False, tolerances_modified=False,
        generic_pose_gate_passed=False, native_metric_input_admitted=False,
        full_A_K_complete=False,
    )
    output = P/'source-contract-and-diagnostic-join.json'
    with output.open('x') as h:
        json.dump(result, h, ensure_ascii=False, indent=2, allow_nan=False)
        h.write('\n')
    print(json.dumps({'path': str(output), 'sha256': sha(output), 'cross_tab': cells,
                      'native_metric_input_admitted': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
