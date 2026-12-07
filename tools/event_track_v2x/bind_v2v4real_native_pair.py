"""Bind reviewed candidate weights to native official-test inference assets."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file
from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_pair_baselines import FEATURE_RECIPE, load_assets
from transvision.models.event_track_v2x.paper_protocol import PAPER, PaperProtocol


def bind(args):
    root = Path(args.training).resolve()
    training = root / 'training-receipt.json'
    weights = root / 'weights.pt'
    if sha_file(training) != args.training_sha256:
        raise ValueError('candidate training receipt changed')
    record = json.loads(training.read_bytes())
    history = record['history']
    if (record['optimizer_steps'] <= 0 or len(history) != 24
            or [row['epoch'] for row in history] != list(range(1, 25))
            or any(not math.isfinite(row['train_holdout_loss']) for row in history)
            or record['best_epoch'] != min(history, key=lambda row: row['train_holdout_loss'])['epoch']
            or not record['fit_sequences'] or not record['holdout_sequences']
            or set(record['fit_sequences']) & set(record['holdout_sequences'])):
        raise ValueError('completed training with train-only holdout selection required')
    cache = NativePaperCache(args.cache, args.cache_sha256)
    checkpoint = dict(kind='rbf_pair_checkpoint_v1', dataset='v2v4real', fit_split='train',
                      candidate_protocol=PAPER, feature_recipe=FEATURE_RECIPE, fixture=False,
                      seed=record['seed'], architecture=record['architecture'],
                      calibration_sha256=args.calibration_sha256, frozen_cache_identity=frozen_cache_identity(cache),
                      training_receipt=dict(path=training.name, sha256=args.training_sha256),
                      weights=dict(path=weights.name, sha256=sha_file(weights)))
    content = canonical(checkpoint)
    digest = hashlib.sha256(content).hexdigest()
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    path = root / 'pair-checkpoint.json'
    # A temporary sibling lets the normal reader verify relative weights and receipt paths.
    with NamedTemporaryFile(dir=root, prefix='.pair-checkpoint-') as pending:
        pending.write(content)
        pending.flush()
        load_assets(pending.name, digest, args.calibration, args.calibration_sha256, cache=cache,
                    protocol=protocol, fixture=False, method='learned-ci',
                    calibration_receipt=args.calibration_receipt,
                    calibration_receipt_sha256=args.calibration_receipt_sha256)
        if json.loads(cache.manifest_json)['split'] != protocol.split:
            raise ValueError('official test cache required')
        with path.open('xb') as stream:
            stream.write(content)
    print(json.dumps(dict(path=str(path), sha256=digest, cache_manifest_sha256=args.cache_sha256,
                          candidate_binding_verified=True, paper_results_verified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('training', 'training-sha256', 'cache', 'cache-sha256', 'calibration',
                  'calibration-sha256', 'calibration-receipt', 'calibration-receipt-sha256'):
        parser.add_argument('--' + field, required=True)
    bind(parser.parse_args())
