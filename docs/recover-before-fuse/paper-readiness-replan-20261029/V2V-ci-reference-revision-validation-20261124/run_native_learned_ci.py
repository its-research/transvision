"""Replay a native learned pair method using an independently bound seed model."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from tools.event_track_v2x.run_paper_pair_baselines import run
from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
from transvision.models.event_track_v2x.paper_pair_baselines import load_assets
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
from transvision.models.event_track_v2x.tracking_v2 import TrackingConfigV2

SEEDS = (1337, 2027, 3407)
LEARNED_METHODS = ('learned-ci', 'M0', 'M2', 'M3', 'M4')


def replay(group, root, method='learned-ci'):
    torch.set_num_threads(1)
    seed = SEEDS[group // 3]
    spec = json.loads((root/'inputs.json').read_bytes())[group]
    binding_dir = root/f'bound-{seed}'/'model'
    checkpoint = binding_dir / 'pair-checkpoint.json'
    proof = json.loads((binding_dir/'binding-receipt.json').read_bytes())
    if (proof['seed'] != seed or proof['checkpoint_sha256'] != sha_file(checkpoint)
            or proof['official_test_cache_sha256'] != spec['cache_sha256']
            or proof['calibration_sha256'] != spec['calibration_sha256']
            or proof['calibration_receipt_sha256'] != spec['receipt_sha256']):
        raise ValueError('cohort does not match the independently bound model')
    cache = NativePaperCache(root/spec['cache'], spec['cache_sha256'])
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    model, calibration, binding = load_assets(
        checkpoint, proof['checkpoint_sha256'], root/spec['calibration'], spec['calibration_sha256'],
        cache=cache, protocol=protocol, fixture=False, method=method,
        calibration_receipt=root/spec['receipt'], calibration_receipt_sha256=spec['receipt_sha256'])
    schedule = root/spec['schedule']
    if sha_file(schedule) != spec['schedule_sha256']:
        raise ValueError('cohort schedule changed')
    events = [json.loads(line) for line in schedule.open()]
    first = {}
    for event in events:
        first.setdefault(event['sequence_id'], event['event_id'])
    missing = [event for event in events if len(event['deliveries']) == 1]
    if (len(events) != 1993 or len(first) != 9 or len(missing) != (9 if group % 3 == 2 else 0)
            or any(event['event_id'] != first[event['sequence_id']]
                   or event['deliveries'][0]['side'] != 'vehicle-side' for event in missing)):
        raise ValueError('official schedule opening source inventory differs')
    binding.update(cohort=group, delay_ms=(0, 100, 200)[group % 3],
                   independent_binding_receipt_sha256=sha_file(binding_dir/'binding-receipt.json'))
    print(f'NATIVE_PAIR_INPUT_READY {method} {group} {seed} {len(events)} {len(missing)}', flush=True)
    result = run(cache, events, root/f'output-{group}', protocol=protocol,
                 configuration=dict(method=method, tracking=asdict(TrackingConfigV2())),
                 model=model, calibration=calibration, binding=binding, fixture=False)
    print(f'NATIVE_PAIR_COMPLETE {method} {group} {result["completed_events"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=int, choices=range(9))
    parser.add_argument('root', type=Path)
    parser.add_argument('--method', choices=LEARNED_METHODS, default='learned-ci')
    args = parser.parse_args()
    replay(args.group, args.root, args.method)
