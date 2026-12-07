"""Verify native train-only inputs for a seed-bound resource scan."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_native_baseline_inputs import COMPOSITION, ROOT, index_cache, original_path
from collect_native_clearml import OUT
from read_native_metric_receipt import digest

GT = OUT.parent/'artifacts/v2v4real-full-train-world-BEV-evaluation-GT-20261011/manifest.json'
NATIVE_TRAIN_GT = OUT.parent/'artifacts/v2v4real-full-train-native-vehicle-signed-GT-20261011/full-train-union/manifest.json'
AFFINE_READBACK = ROOT/'native-resource-train-affine-readback.json'


def frame_key(row, clock_field):
    return row['sequence_id'],row['frame_id'],row[clock_field]


def verify_train_affine():
    import numpy as np
    from tools.event_track_v2x import evaluate_paper

    manifest = json.loads(GT.read_bytes())
    assert manifest['protocol']['dataset'] == 'v2v4real' and manifest['protocol']['split'] == 'train'
    roi = manifest['roi']
    assert roi['kind'] == 'ego_xy_rectangle' and roi['pose_adapter'] == 'original_affine_inverse_v1'
    projection = original_path(manifest['projection'])
    poses = {}
    for row in map(json.loads, projection.open()):
        if row['is_ego']:
            key = (row['sequence_id'], row['frame_key'])
            assert key not in poses
            poses[key] = np.asarray(row['source_to_world'])
    labels = GT.parent/manifest['ground_truth']['path']
    assert digest(labels) == manifest['ground_truth']['sha256']
    bounds = np.asarray(roi['bounds_xy'])
    order = []
    inside = objects = legacy_failures = 0
    max_coordinate_delta = max_inverse_residual = 0.
    policy = evaluate_paper.class_policy()
    for row in map(json.loads, labels.open()):
        key = frame_key(row, 'box_reference_timestamp_us')
        order.append(key)
        source = poses.pop(key[:2])
        assert np.array_equal(source, row['source_to_world'])
        matrix, offset = evaluate_paper.ego_rectangle_pose(roi, row)
        residual = np.max(np.abs(source @ np.asarray(row['world_to_ego_affine']) - np.eye(4)))
        max_inverse_residual = max(max_inverse_residual, float(residual))
        linear = source[:3, :3]
        legacy_failures += not np.allclose(linear.T @ linear, np.eye(3))
        boxes = row['objects']
        assert len({box['track_id'] for box in boxes}) == len(boxes)
        assert all(box['class_label'] == 'vehicle' and policy.native_vehicle(box['raw_class']) for box in boxes)
        means = np.asarray([box['mean'] for box in boxes]).reshape(-1, 9)
        assert np.isfinite(means).all() and np.all(means[:, 3:6] > 0)
        world = means[:, :3]
        actual = world @ matrix + offset
        reference = np.linalg.solve(linear, (world - source[:3, 3]).T).T
        max_coordinate_delta = max(max_coordinate_delta, float(np.max(np.abs(actual - reference), initial=0.)))
        votes = np.all((bounds[:2] <= actual[:, :2]) & (actual[:, :2] <= bounds[2:]), axis=1)
        expected = np.all((bounds[:2] <= reference[:, :2]) & (reference[:, :2] <= bounds[2:]), axis=1)
        assert np.array_equal(votes, expected), key
        inside += int(votes.sum())
        objects += len(boxes)
    assert not poses and len(order) == manifest['frames'] == 7105 and objects == manifest['objects'] == 92218
    assert len({key[0] for key in order}) == 32
    schedules = [r['schedule'] for r in json.loads(COMPOSITION.read_bytes())['runs'] if r['split'] == 'train']
    assert len(schedules) == 9
    for spec in schedules:
        with original_path(spec).open() as stream:
            assert [frame_key(row, 'reference_us') for row in map(json.loads, stream)] == order
    proof = dict(observed_at=datetime.now().astimezone().isoformat(), split='train',
        gt_manifest_sha256=digest(GT), gt_payload_sha256=digest(labels), projection_sha256=digest(projection),
        source_evaluator_sha256=digest(Path(evaluate_paper.__file__)), frames=len(order), sequences=32,
        counts=dict(legacy_rigid_failures=legacy_failures, objects=objects, inside=inside),
        outside_roi=objects-inside, max_coordinate_delta_against_linear_solve=max_coordinate_delta,
        max_affine_inverse_residual=max_inverse_residual, roi_decisions_equal=True,
        ordered_schedule_sha256=[spec['sha256'] for spec in schedules], metric_runtime_executed=False)
    temporary = AFFINE_READBACK.with_suffix('.partial')
    temporary.write_text(json.dumps(proof, indent=2)+'\n')
    temporary.replace(AFFINE_READBACK)
    print(AFFINE_READBACK, flush=True)


def main():
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.paper_evaluation_policy import VEHICLE_PROTOCOL,NATIVE_VEHICLE_SELECTION
    from transvision.models.event_track_v2x.paper_nominal_admission import validate
    from transvision.models.event_track_v2x.paper_protocol import PaperProtocol

    gt = json.loads(GT.read_bytes())
    protocol = asdict(PaperProtocol('v2v4real','train',evaluation_class='vehicle'))
    assert gt['kind']=='rbf_paper_evaluation_gt_v1' and gt['fixture'] is False
    assert gt['protocol']==protocol and gt['evaluation_protocol']==VEHICLE_PROTOCOL
    assert gt['native_label_source']==NATIVE_VEHICLE_SELECTION
    native = json.loads(NATIVE_TRAIN_GT.read_bytes())
    assert digest(NATIVE_TRAIN_GT)==gt['parent_GT_manifest_sha256']
    assert native['split']=='train' and native['test_payloads_read'] is False
    assert native['oracle_all_ids_and_roi_match'] and native['oracle_compared_frames']==native['paired_frames']==7105
    original_path(gt['projection'])
    labels = GT.parent/gt['ground_truth']['path']
    assert digest(labels)==gt['ground_truth']['sha256']
    truth = [json.loads(line) for line in labels.open()]
    gt_keys = {frame_key(r,'box_reference_timestamp_us') for r in truth}
    assert len(gt_keys)==len(truth)==gt['frames']==7105
    sequences = {r['sequence_id'] for r in truth}
    assert sequences==set(gt['sequence_clusters']) and len(sequences)==32
    assert sum(len(r['objects']) for r in truth)==gt['objects']==92218

    official = json.loads(COMPOSITION.read_bytes())['runs']
    train = [r for r in official if r['split']=='train']
    assert len(train)==9
    caches,identities,groups = {},{},{}
    with TemporaryDirectory() as temporary:
        for row in train:
            seed = row['seed']
            manifest = original_path(row['cache_manifest'])
            checkpoint = original_path(row['checkpoint'])
            if seed not in caches:
                caches[seed] = index_cache(manifest,row['cache_manifest']['sha256'],'train')
                scorer = json.loads(checkpoint.read_bytes())
                assert scorer['seed']==seed and scorer['data_split']=='train' and scorer['fixture'] is False
                identity = frozen_cache_identity(caches[seed])
                assert scorer['frozen_cache_identity']==identity
                identities[seed] = identity
            assert row['cache_manifest']['sha256']==caches[seed].manifest_sha256
            schedule = original_path(row['schedule'])
            events = [json.loads(line) for line in schedule.open()]
            assert len(events)==len(gt_keys) and {frame_key(r,'reference_us') for r in events}==gt_keys
            config = original_path(row['configuration'])
            configuration = json.loads(config.read_bytes())
            nominal = original_path(row['nominal_admission'])
            admission = json.loads(nominal.read_bytes())
            for record in admission.values():
                record['path'] = str(original_path(record))
            resolved = Path(temporary)/f'{seed}-admission.json'
            resolved.write_text(json.dumps(admission,sort_keys=True))
            proof = validate(caches[seed],events,configuration,resolved,digest(resolved))
            assert all(proof[key]==value for key,value in row['nominal_binding'].items() if key!='admission_sha256')
            delay = proof['schedule']['remote_delay_us']
            target = groups.setdefault(delay,{})
            assert seed not in target
            target[seed] = dict(cache_manifest=dict(path=str(manifest),sha256=row['cache_manifest']['sha256']),
                schedule=dict(path=str(schedule),sha256=row['schedule']['sha256']),
                gt_manifest=dict(path=str(GT),sha256=digest(GT)),
                original_nominal_admission=dict(path=str(nominal),sha256=row['nominal_admission']['sha256']),
                resolved_nominal_admission=admission,
                original_configuration=dict(path=str(config),sha256=row['configuration']['sha256']),
                checkpoint=dict(path=str(checkpoint),sha256=row['checkpoint']['sha256']))
            print('TRAIN_RESOURCE_INPUT_READY',seed,delay,len(events),flush=True)
    assert set(groups)=={0,100000,200000} and all(set(rows)=={1337,2027,3407} for rows in groups.values())
    result = dict(official_train_only=True,protocol=protocol,events_per_group=len(gt_keys),sequences=len(sequences),
                  gt_objects=gt['objects'],gt_payload_sha256=gt['ground_truth']['sha256'],
                  gt_native_oracle_parent_sha256=gt['parent_GT_manifest_sha256'],
                  gt_projection_sha256=gt['projection']['sha256'],
                  gt_prior_metric_adapter_qualified=gt['complete_metric_adapter_qualified'],
                  original_composition_sha256=digest(COMPOSITION),seed_frozen_identities=identities,
                  groups_by_delay_us=groups)
    out = ROOT/'native-resource-train-input-readback.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--affine-only', action='store_true')
    if parser.parse_args().affine_only:
        verify_train_affine()
    else:
        main()
        verify_train_affine()
