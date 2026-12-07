"""One side of a frozen real-event comparison, for a separately admitted Linux GPU.

No scheduler, task creation, download, deletion, or existing-output reuse. Run
original and candidate separately with the same inputs/sequence/event prefix.
This entry produces evidence only; completion is not a parity acceptance.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
import types
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN_SHA256 = '235397f9a2fb3c3cf8f8cd068bc21f65f22d9cd36255a27f96234a379b7c4644'


def normalized_uuid(value):
    if isinstance(value, (bytes, bytearray)):
        return uuid.UUID(bytes=bytes(value))
    return uuid.UUID(str(value).removeprefix('GPU-'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for raw in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(raw)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('original', 'candidate'), required=True)
    parser.add_argument('--prepared-inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--events', type=int, required=True)
    parser.add_argument('--expected-gpu-uuid', required=True)
    args = parser.parse_args()
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert args.events > 0 and not args.output.exists()
    assert all(not p.is_symlink() for p in (args.output, *args.output.parents))
    assert len(os.sched_getaffinity(0)) > 0
    frozen = json.loads((HERE / 'full-runtime-source-binding.json').read_text())
    root = HERE / ('runtime-' + args.variant)
    for row in frozen['files']:
        assert sha(root / row['path']) == row[args.variant + '_sha256'], row['path']
    plan_path = HERE.parent / 'teacher-authorized-restart-20261011/four-A100-compact-20261020/plan-candidate.json'
    assert sha(plan_path) == PLAN_SHA256
    plan = json.loads(plan_path.read_text())
    base = args.prepared_inputs.resolve()
    assert sha(base / 'events.json') == plan['events']['sha256']
    assert sha(base / 'checkpoint/checkpoint.json') == plan['checkpoint']['sha256']
    ck = json.loads((base / 'checkpoint/checkpoint.json').read_text())
    assert ck['weights']['path'] == 'weights.pt'
    assert sha(base / 'checkpoint/weights.pt') == ck['weights']['sha256']
    manifests = [p for p in (base / 'cache').rglob('manifest.json')
                 if sha(p) == plan['cache_manifest']['sha256']]
    assert len(manifests) == 1
    event_asset = json.loads((base / 'events.json').read_text())
    assert len(event_asset['events']) == 7445 and len(event_asset['origin_us_by_sequence']) == 46
    all_events = [e for e in event_asset['events'] if e['sequence_id'] == args.sequence]
    assert len(all_events) >= args.events
    events = all_events[:args.events]
    sys.path.insert(0, str(root))
    for name in ('transvision', 'transvision.models', 'transvision.models.event_track_v2x'):
        module = types.ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split('.')))]
        sys.modules[name] = module
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert normalized_uuid(props.uuid) == normalized_uuid(args.expected_gpu_uuid)
    capability = torch.cuda.get_device_capability(0)
    assert 'sm_' + ''.join(map(str, capability)) in torch.cuda.get_arch_list()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transvision.models.event_track_v2x.forest_cache_stream import VerifiedForestCache
    from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
    from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
    from transvision.models.event_track_v2x.exclusive_witness_paper_runtime import replay, default_configuration
    config = plan['configuration']
    assert config == default_configuration(plan['method'], allocation='teacher', width=4)
    cache = VerifiedForestCache(manifests[0].parent, plan['cache_manifest']['sha256'])
    scorer, ck = load_identity_checkpoint(base / 'checkpoint', plan['checkpoint']['sha256'],
                                         config=PaperForestTrackingConfig(**config['state']), device='cuda:0')
    assert frozen_cache_identity(cache) == ck['frozen_cache_identity']
    assert ck['seed'] == plan['seed'] == 3407
    assert ck['row_protocol']['candidate_protocol'] == 'rbf-all-class-top64-v1'
    assert event_asset['cache_manifest_sha256'] == cache.manifest_sha256
    binding = dict(candidate_protocol='rbf-all-class-top64-v1', dataset='spd', fit_split='train',
                   checkpoint_sha256=plan['checkpoint']['sha256'], model_sha256=ck['model_sha256'],
                   seed=ck['seed'], frozen_cache_identity=ck['frozen_cache_identity'])
    torch.cuda.synchronize()
    wall, cpu = time.perf_counter(), time.process_time()
    with torch.inference_mode():
        receipt = replay(cache, events, args.output, protocol=PaperProtocol('spd', 'train'),
                         configuration=config, scorer=scorer, model_binding=binding, fixture=False)
    torch.cuda.synchronize()
    measured = dict(wall_seconds=time.perf_counter() - wall, CPU_seconds=time.process_time() - cpu,
                    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    peak_RSS_scope='process_lifetime_including_input_loading', variant=args.variant,
                    sequence=args.sequence, event_count=args.events, gpu_uuid=str(props.uuid),
                    torch=torch.__version__, CUDA=torch.version.cuda, python=sys.version,
                    source_binding_sha256=sha(HERE / 'full-runtime-source-binding.json'),
                    plan_sha256=sha(plan_path), receipt_sha256=sha(args.output / 'receipt.json'),
                    exact_witness_target_action_output_comparison_pending=True,
                    full_teacher_acceptance=False)
    assert receipt['completed_events'] == args.events
    for row in frozen['files']:
        assert sha(root / row['path']) == row[args.variant + '_sha256']
    with (args.output / 'comparison-side-measurement.json').open('x') as stream:
        json.dump(measured, stream, indent=2)
        stream.write('\n')
    print(json.dumps(measured))


if __name__ == '__main__':
    main()
