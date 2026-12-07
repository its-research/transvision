"""Build train-only same-frame pair targets from independently admitted native labels."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tools.event_track_v2x.v2v4real_identity_supervision_native_v2 import source_supervision
from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
from transvision.models.event_track_v2x.paper_native_cache import NativeDetectionFrame, NativePaperCache
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
from transvision.models.event_track_v2x.prediction_features import encode_features, match_predictions


def checked_json(path, expected):
    if sha_file(path) != expected:
        raise ValueError(f'input digest mismatch: {path.name}')
    return json.loads(path.read_bytes())


def targets(left, right, left_labels, right_labels, explicit_links):
    """Use frame-local native links and retain ambiguous alternatives as unknown."""
    mapped = [[labels[j] if j >= 0 else None for j in matches]
              for matches, labels in ((left, left_labels), (right, right_labels))]
    positive = np.zeros((len(left), len(right)), dtype=bool)
    known = np.zeros_like(positive)
    for i, a in enumerate(mapped[0]):
        for j, b in enumerate(mapped[1]):
            if a is None or b is None:
                known[i, j] = (a is not None and a.status == 'matched') or (b is not None and b.status == 'matched')
            elif a.status == b.status == 'matched':
                positive[i, j] = (int(left[i]), int(right[j])) in explicit_links
                known[i, j] = positive[i, j] or (a.cross_linked and b.cross_linked and a.identity != b.identity)
    if np.any(positive.sum(0) > 1) or np.any(positive.sum(1) > 1):
        raise ValueError('pair positives are not one-to-one')
    # Certify unmatched only when every available opposite candidate is known negative.
    left_known = positive.any(1) | (known.all(1) & np.array([a is not None and a.status == 'matched' for a in mapped[0]], dtype=bool))
    right_known = positive.any(0) | (known.all(0) & np.array([b is not None and b.status == 'matched' for b in mapped[1]], dtype=bool))
    return positive, known, left_known, right_known


def build(root, spec, output):
    protocol = PaperProtocol('v2v4real', 'train', evaluation_class='vehicle')
    label_root = root / 'labels'
    proof = checked_json(label_root / 'acceptance.json', spec['label_acceptance_sha256'])
    receipt = checked_json(label_root / 'candidate.json', proof['candidate_receipt_sha256'])
    label_path = label_root / 'source-labels.jsonl'
    if (proof['all_source_geometry_and_native_ids_verified'] is not True or proof['official_test_read'] is not False
            or receipt['split'] != 'train' or receipt['official_test_read'] is not False
            or sha_file(label_path) != receipt['source_labels_sha256']):
        raise ValueError('independently admitted train supervision required')
    rows = [json.loads(line) for line in label_path.read_bytes().splitlines()]
    annotation_frames, index, schedule = source_supervision(rows)
    labels_by_key = {(r['sequence_id'], r['side'], r['frame_key']): r for r in rows}
    cache = NativePaperCache(root / spec['cache'], spec['cache_sha256'])
    if json.loads(cache.manifest_json)['split'] != 'train' or set(cache.index) != set(annotation_frames):
        raise ValueError('train cache does not cover admitted source frames')
    if len(schedule) != 7105 or len(annotation_frames) != 14210:
        raise ValueError('full native train inventory required')
    output.mkdir()
    counts = Counter()
    origins = {}
    sequence = None
    stream = None
    try:
        for step, event in enumerate(schedule, 1):
            scene = event['sequence_id']
            if sequence != scene:
                if stream:
                    stream.close()
                sequence = scene
                stream = (output / f'{scene}.jsonl').open('x')
            keys = [(scene, side, event[field]) for side, field in
                    [('vehicle-side', 'vehicle_frame'), ('infrastructure-side', 'infrastructure_frame')]]
            frames = [NativeDetectionFrame.load(cache.root, json.loads(cache.index[key][0])) for key in keys]
            reference = frames[0].metadata
            origin = origins.setdefault(scene, reference['box_reference_timestamp_us'])
            delta = (frames[1].metadata['box_reference_timestamp_us'] - reference['box_reference_timestamp_us']) / 1e6
            features, matches, labels = [], [], []
            for key, frame in zip(keys, frames):
                selected = protocol.select(frame.raw_scores, frame.class_indices)
                raw = labels_by_key[key]
                boxes = np.array(raw['states_source_lwh'], dtype=np.float64).reshape(-1, 7)
                matches.append(match_predictions(frame.states, frame.raw_scores, frame.class_indices, boxes,
                                                 np.zeros(len(boxes), dtype=int))[selected])
                labels.append([index.targets[a.reference] for a in annotation_frames[key].annotations])
                arrays = dict(scores=frame.raw_scores, class_indices=frame.class_indices,
                              appearance_128=frame.appearance, appearance_valid=frame.appearance_valid)
                features.append(encode_features(frame.states, frame.covariances, arrays, selected, frame.metadata,
                                                reference, delta, origin, None, calibrated_scores=frame.scores))
            a, b = [labels_by_key[key] for key in keys]
            ac, bc = Counter(map(int, a['native_mapped_ids'])), Counter(map(int, b['native_mapped_ids']))
            right_by_id = {int(mid): j for j, mid in enumerate(b['native_mapped_ids']) if bc[int(mid)] == 1}
            links = set()
            for i, raw_id in enumerate(a['native_mapped_ids']):
                mid = int(raw_id)
                j = right_by_id.get(mid)
                if ac[mid] == 1 and j is not None and (int(a['association_ids'][i]) >= 0 or int(b['association_ids'][j]) >= 0):
                    links.add((i, j))
            positive, known, left_known, right_known = targets(*matches, *labels, links)
            shape = positive.shape
            record = dict(frame=event['vehicle_frame'], shape=shape,
                          left=features[0].tolist(), right=features[1].tolist(),
                          positive=np.flatnonzero(positive).tolist(), known=np.flatnonzero(known).tolist(),
                          left_known=np.flatnonzero(left_known).tolist(), right_known=np.flatnonzero(right_known).tolist())
            stream.write(json.dumps(record, separators=(',', ':')) + '\n')
            counts.update(events=1, positive=int(positive.sum()), known=int(known.sum()),
                          left_supervised=int(left_known.sum()), right_supervised=int(right_known.sum()))
            if step == 1 or step % 250 == 0 or step == len(schedule):
                print('PAIR_TARGET_STEP', spec['seed'], step, len(schedule), counts['positive'], flush=True)
    finally:
        if stream:
            stream.close()
    producer = json.loads(cache.manifest_json)['producer']
    bound_inputs = dict(spec, frozen_cache_identity=frozen_cache_identity(cache),
                        calibration_receipt_sha256=producer['calibration_receipt_sha256'])
    manifest = dict(kind='v2v4real_native_pair_supervision_v1', split='train', official_test_read=False,
                    feature_recipe='rbf-all-class-pair-203-v1', counts=dict(counts), inputs=bound_inputs,
                    shards={p.name: sha_file(p) for p in sorted(output.glob('*.jsonl'))})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    spec = json.loads((args.root / 'pair-inputs.json').read_text())[str(args.seed)]
    build(args.root, spec, args.output)
