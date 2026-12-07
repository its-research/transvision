"""Convert an independently read back M1 cohort with the pinned native evaluator."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
HERE = ROOT.parent.parent / 'V2V-original-pose-attestation-candidate-20261027'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'tools/event_track_v2x'))
from prediction_precision_control import CONTRACT, PIN, SOURCE, OriginalPoseAttestor, independent
import evaluate_v2v4real_native_vehicle as native

OUT = Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
CAL = OUT.parent / 'artifacts/v2v4real-native-official-test-actual-GT-nominal-conversion-20261011'
GT_SHA = '101f41ef28773aa88046288140a035aacd423bb55eb0eb5c146824ab37857833'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def frames_from(path):
    with path.open('rb') as stream:
        for line in stream:
            yield native.strict_json(line)


def bind_official_gt(candidate, converted, reference):
    if native.sha(reference) != GT_SHA:
        raise ValueError('accepted main experiment GT bytes changed')
    raw = candidate / 'ground_truth.jsonl'
    raw_sha = native.sha(raw)
    # The evaluation always receives the exact fixed GT artifact. Recomputed GT
    # is an independent check of oracle coverage and binary32 export rounding.
    max_difference = np.zeros(7)
    objects = frames = differing = 0
    for actual, expected in zip(frames_from(raw), frames_from(reference), strict=True):
        assert (actual['sequence_id'], actual['frame_index']) == (expected['sequence_id'], expected['frame_index'])
        for first, second in zip(actual['objects'], expected['objects'], strict=True):
            assert {k: v for k, v in first.items() if k != 'box_hwlxyzry'} == {
                k: v for k, v in second.items() if k != 'box_hwlxyzry'}
            value = np.asarray(first['box_hwlxyzry'])
            target = np.asarray(second['box_hwlxyzry'])
            error = np.abs(value - target)
            limit = 4 * np.finfo(np.float32).eps * np.maximum(1, np.abs(target))
            if not np.all(error <= limit):
                raise ValueError(f'recomputed GT geometry outside binary32 check at {actual["sequence_id"]}/{actual["frame_index"]}')
            max_difference = np.maximum(max_difference, error)
            differing += int(bool(np.any(error)))
            objects += 1
        frames += 1
    assert frames == 1993 and objects == 31419
    proof = dict(kind='fixed_official_gt_readback_v1', recomputed_sha256=raw_sha, official_sha256=GT_SHA,
                 frames=frames, objects=objects, differing_objects=differing,
                 max_absolute_by_hwlxyzry=max_difference.tolist(),
                 check='four binary32 epsilon times max(1, abs(reference))')
    converted.mkdir()
    for name in ('predictions.jsonl', 'identity-map.json'):
        shutil.copyfile(candidate / name, converted / name)
    shutil.copyfile(reference, converted / 'ground_truth.jsonl')
    receipt = json.loads((candidate / 'conversion-receipt.json').read_bytes())
    receipt['ground_truth_sha256'] = GT_SHA
    receipt['fixed_official_ground_truth'] = proof
    receipt['recomputed_conversion_receipt_sha256'] = native.sha(candidate / 'conversion-receipt.json')
    write(converted / 'conversion-receipt.json', receipt)
    result = json.loads((candidate / 'manifest.json').read_bytes())
    result['ground_truth']['sha256'] = GT_SHA
    result['conversion_receipt']['sha256'] = native.sha(converted / 'conversion-receipt.json')
    write(converted / 'manifest.json', result)
    return proof


def convert(group, destination=None, accepted=None):
    import torch

    torch.set_num_threads(1)
    if accepted is None:
        admissions = json.loads((ROOT / 'm1-nine-independent-readback.json').read_bytes())
        accepted, = [r for r in admissions if r['cohort'] == group]
    if accepted['cohort'] != group:
        raise ValueError('replay admission belongs to another cohort')
    if destination is None:
        destination = OUT / 'm1' / f'cohort{group}'
    prediction_path = destination / 'world.jsonl'
    if native.sha(prediction_path) != accepted['predictions_sha256']:
        raise ValueError('prediction bytes differ from independent replay readback')
    spec = json.loads((CAL / 'conversion-input.json').read_bytes())
    spec.pop('original_source_projection')
    spec.update(kind='v2v4real_pinned_original_pose_conversion_v2', fixture=False,
                prediction_class_mapping={'car': 'vehicle'},
                predictions=dict(path=str(prediction_path), sha256=accepted['predictions_sha256']))
    inputs = destination / 'inputs.json'
    write(inputs, spec)
    converted = destination / 'converted'
    candidate = destination / 'converted-candidate'
    native.convert(inputs, native.sha(inputs), SOURCE, candidate)
    gt_proof = bind_official_gt(candidate, converted, CAL / 'conversion/ground_truth.jsonl')

    attestor = OriginalPoseAttestor(HERE / 'source-pins.json', PIN)
    indexed = {}
    for frame in frames_from(prediction_path):
        key = frame['sequence_id'], frame['frame_id']
        mapping = attestor.mapping[key]
        assert frame['box_reference_timestamp_us'] == mapping['box_reference_timestamp_us']
        target = mapping['native_sequence_id'], mapping['native_frame_index']
        assert target not in indexed
        indexed[target] = key, [{k: obj[k] for k in ('track_id', 'score', 'class_label', 'mean')}
                                for obj in frame['predictions']]
    project_world, _ = native.load_geometry(SOURCE)
    frames = objects = 0
    identities = {}
    for row in frames_from(converted / 'predictions.jsonl'):
        sid = row['sequence_id']
        key, source_objects = indexed.pop((sid, row['frame_index']))
        idmap = identities.setdefault(sid, {})
        matrix = attestor.require_record(attestor.records[key], contract=CONTRACT)
        for obj, box in zip(source_objects, row['objects'], strict=True):
            identity = type(obj['track_id']).__name__, str(obj['track_id'])
            assert box['track_id'] == idmap.setdefault(identity, len(idmap))
            assert box['score'] == obj['score']
            assert obj['class_label'] == 'car' and box['class_label'] == 'vehicle' and box['bbox_2d'] == [0] * 4
            corners, expected_box = independent(obj['mean'], matrix)
            np.testing.assert_array_equal(project_world(obj['mean'], matrix)[0], corners)
            np.testing.assert_array_equal(box['box_hwlxyzry'], expected_box)
            objects += 1
        frames += 1
        if frames % 100 == 0:
            print(f'M1_CONVERSION_STEP {group} {frames} 1993', flush=True)
    assert frames == 1993 and len(identities) == 9 and not indexed and attestor.recheck_sources()
    write(destination / 'independent-conversion.json', dict(
        group=group, seed=(1337, 2027, 3407)[group // 3], delay_ms=(0, 100, 200)[group % 3],
        frames=frames, objects=objects, sequences=len(identities),
        replay_archive_sha256=accepted['artifact_sha256'], input_sha256=native.sha(inputs),
        converted_manifest_sha256=native.sha(converted / 'manifest.json'),
        predictions_sha256=native.sha(converted / 'predictions.jsonl'),
        ground_truth_sha256=native.sha(converted / 'ground_truth.jsonl'),
        fixed_official_ground_truth=gt_proof))
    print(f'M1_CONVERSION_COMPLETE {group} {frames} {objects}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=int, choices=range(9))
    convert(parser.parse_args().group)
