"""Train a candidate pair model from V2V4Real frame-local supervised pairs."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.predicted_association_v2 import PredictedAssociation

ARCHITECTURE = {'hidden': 128, 'dropout': .1}


def load_examples(root, expected_sha):
    path = root / 'manifest.json'
    if sha_file(path) != expected_sha:
        raise ValueError('supervision manifest changed')
    manifest = json.loads(path.read_bytes())
    if (manifest['kind'] != 'v2v4real_native_pair_supervision_v1'
            or manifest['split'] != 'train' or manifest['official_test_read'] is not False
            or manifest['counts']['events'] != 7105 or len(manifest['shards']) != 32):
        raise ValueError('complete train-only supervision required')
    groups = {}
    frame_count = 0
    for name, expected in manifest['shards'].items():
        path = root / name
        if path.parent != root or sha_file(path) != expected:
            raise ValueError('supervision shard changed')
        group = []
        for line in path.open():
            frame_count += 1
            r = json.loads(line)
            n, m = r['shape']
            left = np.asarray(r['left'], np.float32).reshape(n, 203)
            right = np.asarray(r['right'], np.float32).reshape(m, 203)
            positive = np.zeros(n*m, dtype=bool)
            known = np.zeros_like(positive)
            positive[r['positive']] = True
            known[r['known']] = True
            if not 0 <= n <= 64 or not 0 <= m <= 64 or not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError('invalid pair input')
            positive, known = positive.reshape(n, m), known.reshape(n, m)
            if np.any(positive & ~known) or np.any(positive.sum(0) > 1) or np.any(positive.sum(1) > 1):
                raise ValueError('invalid one-to-one supervision')
            for i in r['left_known']:
                if not (positive[i].any() or known[i].all()):
                    raise ValueError('left assignment includes unknown alternatives')
            for j in r['right_known']:
                if not (positive[:, j].any() or known[:, j].all()):
                    raise ValueError('right assignment includes unknown alternatives')
            if n and m and known.any():
                group.append((left, right, positive, known, r['left_known'], r['right_known']))
        groups[path.stem] = group
    if frame_count != manifest['counts']['events']:
        raise ValueError('supervision frame coverage differs')
    return manifest, groups


def loss_for_batch(model, batch, device):
    size = len(batch)
    nl = max(len(row[0]) for row in batch)
    nr = max(len(row[1]) for row in batch)
    left = np.zeros((size, nl, 203), np.float32)
    right = np.zeros((size, nr, 203), np.float32)
    target = np.zeros((size, nl, nr), np.float32)
    known = np.zeros((size, nl, nr), bool)
    la = np.full((size, nl), -100, np.int64)
    ra = np.full((size, nr), -100, np.int64)
    for k, (l, r, positives, mask, lk, rk) in enumerate(batch):
        n, m = positives.shape
        left[k, :n], right[k, :m] = l, r
        target[k, :n, :m], known[k, :n, :m] = positives, mask
        for i in lk:
            matches = np.flatnonzero(positives[i])
            la[k, i] = matches[0] if len(matches) else nr
        for j in rk:
            matches = np.flatnonzero(positives[:, j])
            ra[k, j] = matches[0] if len(matches) else nl
    left, right, target, known, la, ra = [torch.as_tensor(v, device=device) for v in (left, right, target, known, la, ra)]
    logits, ld, rd = model(left, right)
    bce = F.binary_cross_entropy_with_logits(logits[known], target[known])
    gated = logits.masked_fill(~known, -1e4)
    left_logits = torch.cat((gated, ld.unsqueeze(-1)), dim=-1)
    right_logits = torch.cat((gated.transpose(1, 2), rd.unsqueeze(-1)), dim=-1)
    assignment = sum(F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction='sum')
                     / labels.ne(-100).sum().clamp_min(1)
                     for scores, labels in ((left_logits, la), (right_logits, ra)))
    return bce + assignment


def train(root, expected_sha, partition, seed, output, device, lineage=None):
    manifest, groups = load_examples(root, expected_sha)
    training_input = manifest['inputs']
    if lineage is not None:
        if lineage['cache_sha256'] != training_input['cache_sha256']:
            raise ValueError('training target references another detection cache')
        for key in ('frozen_cache_identity', 'calibration_receipt_sha256'):
            if key in training_input and training_input[key] != lineage[key]:
                raise ValueError(f'training target disagrees with cache {key}')
        training_input = {**training_input, **lineage}
    if set(('frozen_cache_identity', 'calibration_receipt_sha256')) - set(training_input):
        raise ValueError('training needs the frozen cache and calibration receipt binding')
    fit, holdout = set(partition['fit_sequences']), set(partition['holdout_sequences'])
    if (not fit or not holdout or fit & holdout or set(groups) != fit | holdout or manifest['inputs']['seed'] != seed):
        raise ValueError('partition must cover the same seed and disjoint train sequences')
    examples = [row for scene in sorted(fit) for row in groups[scene]]
    if not examples or any(not groups[scene] for scene in holdout):
        raise ValueError('no supervision in one or more required partitions')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PredictedAssociation(**ARCHITECTURE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    output.mkdir()
    batch_size, epochs = 16, 24
    total, step, best_loss = epochs * math.ceil(len(examples) / batch_size), 0, math.inf
    start = time.monotonic()
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(examples))
        model.train()
        for offset in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[offset:offset + batch_size]]
            loss = loss_for_batch(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite pair loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0 or step == total:
                elapsed = time.monotonic() - start
                print('PAIR_TRAIN_STEP', seed, step, total, round(elapsed / step * (total-step), 1), flush=True)
        model.eval()
        with torch.no_grad():
            per_sequence = []
            for scene in sorted(holdout):
                rows = groups[scene]
                losses = [float(loss_for_batch(model, rows[i:i + batch_size], device))
                          for i in range(0, len(rows), batch_size)]
                per_sequence.append(float(np.mean(losses)))
        validation = float(np.mean(per_sequence))
        history.append(dict(epoch=epoch, train_holdout_loss=validation))
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, output / 'weights.pt')
    receipt = dict(kind='v2v4real_native_pair_candidate_training_v1', dataset='v2v4real', fit_split='train',
                   candidate_protocol='rbf-all-class-top64-v1', seed=seed, fixture=False,
                   architecture=ARCHITECTURE, training_input=training_input, supervision_sha256=expected_sha,
                   official_test_read=False, optimizer_steps=step, best_epoch=best_epoch, history=history,
                   weights_sha256=sha_file(output / 'weights.pt'), fit_sequences=sorted(fit), holdout_sequences=sorted(holdout))
    (output / 'training-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('manifest_sha256')
    parser.add_argument('partition', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--lineage', type=Path)
    args = parser.parse_args()
    lineage = json.loads(args.lineage.read_bytes()) if args.lineage else None
    train(args.data, args.manifest_sha256, json.loads(args.partition.read_bytes()), args.seed, args.output, args.device, lineage)
