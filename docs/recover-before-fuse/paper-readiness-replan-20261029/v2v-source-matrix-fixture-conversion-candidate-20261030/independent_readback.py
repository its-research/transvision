"""Prepared full fixture readback; no model, metric, or real-cohort admission.

Rebuild expected object values directly with SHA-pinned author definitions,
without calling the candidate converter or its load_geometry closure.
"""
from pathlib import Path
import ast
import json
import sys
import types
import fixture_adapter as candidate


def author_operators(source, original):
    import numpy as np
    import torch
    original.geometry_evidence(source)
    trees = {Path(rel).name: ast.parse((Path(source) / rel).read_bytes())
             for rel in original.GEOMETRY_HASHES}

    def extract(filename, names, namespace):
        nodes = [n for n in trees[filename].body if isinstance(n, ast.FunctionDef) and n.name in names]
        if sorted(n.name for n in nodes) != sorted(names):
            raise ValueError('author geometry definitions missing or duplicated')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<independent-author-definitions>', 'exec'), namespace)

    common = dict(np=np, torch=torch)
    extract('common_utils.py', ['check_numpy_to_torch', 'rotate_points_along_z'], common)
    boxes = dict(np=np, torch=torch, sys=sys, common_utils=types.SimpleNamespace(**common))
    extract('box_utils.py', ['boxes_to_corners_3d', 'project_box3d', 'corner_to_center'], boxes)
    exports = {}
    for predicted, name, variable in (
        (True, 'transform_and_save_detection_to_ab3dmot_format', 'v2v4real_detection'),
        (False, 'transform_and_save_tracking_label_to_ab3dmot_format', 'v2v4real_gt'),
    ):
        functions = [n for n in trees['inference.py'].body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(functions) != 1:
            raise ValueError('unique author exporter required')
        nodes = sorted([n for n in ast.walk(functions[0]) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'boxes_3d' for t in n.targets)],
                       key=lambda n: n.lineno)
        if len(nodes) != 3:
            raise ValueError('author array export differs')
        exports[predicted] = (compile(ast.Module(body=nodes, type_ignores=[]),
                                      '<independent-author-array-export>', 'exec'), variable)

    def export(corners, predicted):
        code, variable = exports[predicted]
        scope = {variable: np.asarray(corners), 'np': np,
                 'box_utils': types.SimpleNamespace(**boxes)}
        exec(code, scope)
        return scope['boxes_3d'][0].tolist()

    def prediction(mean, transform):
        corners = boxes['boxes_to_corners_3d'](np.asarray([mean[:7]], dtype=np.float64), order='lwh')
        projected = boxes['project_box3d'](corners, np.asarray(transform, dtype=np.float64))
        return export(projected, True)

    def ground_truth(corners):
        # Direct original native GT only: no ego/world/ego roundtrip.
        return export(np.asarray([corners], dtype=np.float32), False)

    return prediction, ground_truth


def exact_objects(actual, expected):
    # Equality of canonical serialized values is stricter than the retained
    # numerical tolerance and also checks scores, IDs, order, and classes.
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if canonical(actual) != canonical(expected):
        raise ValueError('independent original-author object values differ')


def readback(*, input_manifest, input_sha256, source, output):
    output = Path(output)
    if candidate.sha(candidate.WRAPPER) != candidate.CONTRACT['original_wrapper_sha256']:
        raise ValueError('original converter source differs')
    candidate.descriptor(json.loads((candidate.P / 'candidate-contract.json').read_bytes()))
    original = candidate.load_module(candidate.WRAPPER, '_original_fixture_output_schema')
    spec = original.strict_json(Path(input_manifest).read_bytes())
    candidate.fixture_manifest(input_manifest, input_sha256)
    roles = ('predictions', 'ground_truth_manifest', 'frame_mapping', 'world_to_ego')
    paths = {k: original.bound_file(Path(input_manifest).parent, spec[k]) for k in roles}
    pins = original.strict_json(candidate.PINS.read_bytes())
    if candidate.sha(candidate.PINS) != candidate.CONTRACT['attestation_pins_sha256']:
        raise ValueError('original pose pins differ')
    if spec['frame_mapping']['sha256'] != pins['mapping_sha256'] or spec['world_to_ego']['sha256'] != pins['pose_sha256']:
        raise ValueError('fixture did not use original pose/mapping bytes')
    if candidate.sha(pins['binding_path']) != pins['binding_sha256']:
        raise ValueError('original sidecar authority differs')
    authority = original.strict_json(Path(pins['binding_path']).read_bytes())
    if spec['ground_truth_manifest']['sha256'] != authority['GT_manifest_sha256']:
        raise ValueError('fixture did not use original native GT manifest')
    gt_spec = original.strict_json(paths['ground_truth_manifest'].read_bytes())
    gt_path = original.bound_file(paths['ground_truth_manifest'].parent,
                                 {'path': 'frames.jsonl', 'sha256': gt_spec['frames_sha256']})
    mapping = original.indexed_rows(original.jsonl(paths['frame_mapping']), original.source_key, 'mapping')
    poses = original.indexed_rows(original.jsonl(paths['world_to_ego']), original.source_key, 'pose')
    gt = original.indexed_rows(original.jsonl(gt_path), original.source_key, 'GT')
    predictions = original.indexed_rows(original.jsonl(paths['predictions']),
        lambda row: (row['sequence_id'], row['frame_id'], row['box_reference_timestamp_us']), 'fixture prediction')
    targets = {(m['native_sequence_id'], m['native_frame_index']): key for key, m in mapping.items()}
    expected_frames = [(sid, index) for sid, count in original.SEQUENCES.items() for index in range(count)]
    if set(targets) != set(expected_frames) or len(targets) != 1993 or set(gt) != set(poses) or set(gt) != set(mapping):
        raise ValueError('full original frame linkage required')
    manifest_path = output / 'manifest.json'
    # This validates frozen native schema/source/coverage only, not metrics.
    original.validate(manifest_path, candidate.sha(manifest_path), source)
    manifest = original.strict_json(manifest_path.read_bytes())
    if manifest.get('fixture') is not True:
        raise ValueError('fixture output must remain labelled')
    bound = {k: original.bound_file(output, manifest[k])
             for k in ('predictions', 'ground_truth', 'conversion_receipt')}
    receipt = original.strict_json(bound['conversion_receipt'].read_bytes())
    if (receipt.get('fixture_control_only') is not True or receipt.get('generic_rigid_admission') is not False
            or receipt.get('full_rbf_native_path_accepted') is not False
            or receipt.get('paper_performance_complete') is not False
            or receipt.get('conversion_receipt_independently_accepted') is not False
            or receipt.get('wrapper_sha256') != candidate.sha(candidate.P / 'fixture_adapter.py')
            or receipt.get('original_wrapper_sha256') != candidate.CONTRACT['original_wrapper_sha256']
            or receipt.get('pose_representation_contract') != candidate.CONTRACT):
        raise ValueError('derived fixture provenance or qualification flags differ')
    actual_gt = original.read_frames(bound['ground_truth'], False)
    actual_predictions = original.read_frames(bound['predictions'], True)
    native_source = original.source_evidence(source)
    geometry_source = original.geometry_evidence(source)
    watched = [Path(input_manifest), *paths.values(), gt_path, manifest_path, *bound.values(), output / 'identity-map.json']
    before = {str(p): candidate.sha(p) for p in watched}
    predict_box, gt_box = author_operators(source, original)
    identity_maps, predicted_objects, gt_objects, excluded = {}, 0, 0, 0
    required_predictions = set()
    for index, native_key in enumerate(expected_frames):
        key = targets[native_key]
        m, pose = mapping[key], poses[key]
        pkey = (key[0], m['prediction_frame_id'], m['box_reference_timestamp_us'])
        required_predictions.add(pkey)
        expected_gt, expected_predictions = [], []
        for obj in gt[key]['objects']:
            expected_gt.append(dict(track_id=obj['track_id'], class_label='vehicle',
                box_hwlxyzry=gt_box(obj['corners_ego']), bbox_2d=[0, 0, 0, 0]))
        ids = identity_maps.setdefault(native_key[0], {})
        for obj in predictions[pkey]['predictions']:
            if spec['prediction_class_mapping'][obj['class_label']] is None:
                excluded += 1
                continue
            identity = (type(obj['track_id']).__name__, str(obj['track_id']))
            native_id = ids.setdefault(identity, len(ids))
            expected_predictions.append(dict(track_id=native_id, class_label='vehicle',
                box_hwlxyzry=predict_box(obj['mean'], pose['world_to_ego']),
                bbox_2d=[0, 0, 0, 0], score=obj['score']))
        exact_objects(actual_gt[index]['objects'], expected_gt)
        exact_objects(actual_predictions[index]['objects'], expected_predictions)
        gt_objects += len(expected_gt)
        predicted_objects += len(expected_predictions)
    if required_predictions != set(predictions):
        raise ValueError('prediction coverage differs')
    expected_ids = {s: [dict(input_type=t, input_track_id=v, native_id=i)
                       for (t, v), i in ids.items()] for s, ids in identity_maps.items()}
    exact_objects(original.strict_json((output / 'identity-map.json').read_bytes()), expected_ids)
    if excluded != receipt['excluded_prediction_objects']:
        raise ValueError('excluded channels count differs')
    after = {str(p): candidate.sha(p) for p in watched}
    if before != after or native_source != original.source_evidence(source) or geometry_source != original.geometry_evidence(source):
        raise ValueError('input/output/source changed during readback')
    return {'kind': 'v2v_source_matrix_fixture_independent_readback_v1',
            'fixture_control_only': True, 'frames': 1993, 'prediction_objects': predicted_objects,
            'GT_objects': gt_objects, 'excluded_prediction_objects': excluded,
            'all_object_values_and_identity_maps_exact': True,
            'GT_extra_world_roundtrip_performed': False, 'source': native_source,
            'geometry_source': geometry_source, 'full_SHA_readback': after,
            'original_semantic_ATOL_RTOL': [1e-8, 1e-8],
            'generic_rigid_admission': False, 'real_prediction_cohort_accepted': False,
            'native_metric_executed': False, 'scientific_acceptance': False}
