"""Prepare explicitly synthetic predictions; no matrix arithmetic or metrics."""
from pathlib import Path
import datetime
import json
import fixture_adapter as c

SOURCE = Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference')
GT = Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-official-test-vehicle-GT-native-identity-fix-v3-20261005/official-test-union/manifest.json')


def main():
    for path, key in [(c.WRAPPER, 'original_wrapper_sha256'), (c.ATTESTOR, 'attestor_sha256'),
                      (c.PINS, 'attestation_pins_sha256')]:
        assert c.sha(path) == c.CONTRACT[key]
    c.descriptor(json.loads((c.P / 'candidate-contract.json').read_bytes()))
    pins = json.loads(c.PINS.read_bytes())
    assert c.sha(pins['binding_path']) == pins['binding_sha256']
    authority = json.loads(Path(pins['binding_path']).read_bytes())
    assert c.sha(GT) == authority['GT_manifest_sha256']
    gt = json.loads(GT.read_bytes())
    assert c.sha(GT.with_name('frames.jsonl')) == gt['frames_sha256']
    pose = Path(authority['sidecars']['world_to_ego.jsonl']['path'])
    mapping = Path(authority['sidecars']['frame_mapping.jsonl']['path'])
    assert c.sha(pose) == pins['pose_sha256'] and c.sha(mapping) == pins['mapping_sha256']
    original = c.load_module(c.WRAPPER, '_fixture_preparation_schema_only')
    source_evidence = original.source_evidence(SOURCE)
    geometry_evidence = original.geometry_evidence(SOURCE)
    rows = original.indexed_rows(original.jsonl(mapping), original.source_key, 'mapping')
    targets = {(v['native_sequence_id'], v['native_frame_index']) for v in rows.values()}
    assert targets == {(s, i) for s, n in original.SEQUENCES.items() for i in range(n)}
    # This is an integration fixture, never a substitute for a model cohort.
    # Two same-spelling identities with distinct types exercise the bijection;
    # excluded channels and empty frames exercise native conversion coverage.
    output = c.P / 'prepared-fixture'
    output.mkdir()
    prediction_path = output / 'synthetic-world-predictions.jsonl'
    empty = 0
    with prediction_path.open('x') as stream:
        for row in rows.values():
            objects = []
            if row['frame_ordinal'] % 7:
                objects = [
                    dict(track_id=0, class_label='car', mean=[10., 20., 1., 4., 2., 1.5, .3, 0., 0.], score=.8),
                    dict(track_id='0', class_label='vehicle', mean=[-3., 2., .5, 3., 1.5, 1.2, -.7, 1., 0.], score=.6),
                    dict(track_id='excluded', class_label='pedestrian', mean=[0., 0., 0., 1., 1., 1., 0., 0., 0.], score=.7),
                ]
            else:
                empty += 1
            value = dict(sequence_id=row['sequence_id'], frame_id=row['prediction_frame_id'],
                         coordinate_frame='world', state_layout=original.WORLD_LAYOUT,
                         box_reference_timestamp_us=row['box_reference_timestamp_us'], predictions=objects)
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
    def bind(path):
        return dict(path=str(path), sha256=c.sha(path))
    manifest = dict(kind='v2v4real_world_to_native_vehicle_conversion_input_v1', fixture=True,
                    source_commit=original.COMMIT,
                    prediction_class_mapping={'car': 'vehicle', 'vehicle': 'vehicle', 'pedestrian': None},
                    predictions=bind(prediction_path), ground_truth_manifest=bind(GT),
                    frame_mapping=bind(mapping), world_to_ego=bind(pose))
    original.write_json(output / 'manifest.json', manifest)
    receipt = dict(kind='v2v_synthetic_conversion_fixture_preparation_v1',
                   at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                   frames=1993, synthetic_empty_frames=empty, fixture_control_only=True,
                   synthetic_predictions_use_GT_objects=False, source=str(SOURCE),
                   source_evidence=source_evidence, geometry_evidence=geometry_evidence,
                   input_manifest=bind(output / 'manifest.json'),
                   original_pose_or_geometry_arithmetic_executed=False,
                   model_or_metric_executed=False, scientific_acceptance=False)
    original.write_json(output / 'preparation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
