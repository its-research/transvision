"""Undeployed Linux full-pipeline byte control, not distributed/model acceptance.

Runs the frozen dataset pipeline and collate on 4 batches x 6 samples for each
of 8 explicit sampler ranks and both sides. This is serial boundary coverage;
it does not simulate 192 worker concurrency or model RNG consumption. No
configuration, source, input, GPU state, or existing experiment is changed.
"""
import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import random
import struct
import sys
import time
import traceback

PLAN_SHA = 'eb1b14fe46aa99e7696e9fbfe1832fc00cb5b0a6ce1edc3ba6a0440000eb2c62'
MANIFEST_SHA = 'bec9c6a6a999ffdfc1ddfdd0abb3aa4ca9ad1a07f634fcb95ed1a2d30c9ebaec'
CODEC_SHA = '00cfb4ab78ac3a63dad186bcdbca15d8760b2bcb5258ef76d9c735389b45b4c4'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def verify_files(root, rows):
    seen = set()
    for row in rows:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or str(rel) in seen:
            raise ValueError('invalid or duplicate frozen member path')
        p = root / rel
        if not p.is_file() or p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('frozen member changed: ' + str(rel))
        seen.add(str(rel))
    return len(seen)


def _tensor_C_order_bytes(value):
    """Original C-order bytes without a full copied bytes object for contiguous float32.

    Other dtypes/layouts retain the frozen conversion. This helper is called only
    after the original CPU/non-grad tensor gate; it does not change that gate.
    """
    import torch
    if value.dtype == torch.float32 and value.is_contiguous() and value.numel() > 0:
        return memoryview(value.numpy()).cast('B')
    return value.numpy().tobytes()


def fingerprint(value):
    """No repr/pickle fallback for scientific batch data; reject unknown types."""
    import numpy as np
    import torch
    from mmcv.parallel import DataContainer
    if isinstance(value, DataContainer):
        return ['DataContainer', fingerprint(value.__dict__)]
    if type(value) is torch.Tensor:
        if value.device.type != 'cpu' or value.requires_grad:
            raise ValueError('only original CPU non-grad pipeline tensors')
        return ['tensor', str(value.dtype), list(value.shape), list(value.stride()),
                value.storage_offset(), hashlib.sha256(_tensor_C_order_bytes(value)).hexdigest()]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            content = fingerprint(value.tolist())
        else:
            content = hashlib.sha256(value.tobytes()).hexdigest()
        return ['array', value.dtype.str, list(value.shape), list(value.strides), content]
    if isinstance(value, np.generic):
        return ['numpy_scalar', value.dtype.str, value.tobytes().hex()]
    if type(value) is dict:
        return ['dict', [[fingerprint(k), fingerprint(v)] for k, v in value.items()]]
    if type(value) in (list, tuple):
        return [type(value).__name__, [fingerprint(v) for v in value]]
    if type(value) is float:
        return ['float64', struct.pack('>d', value).hex()]
    if type(value) in (str, int, bool, bytes) or value is None:
        return [type(value).__name__, value.hex() if type(value) is bytes else value]
    raise TypeError('unhandled batch type: ' + type(value).__module__ + '.' + type(value).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(fingerprint(value), separators=(',', ':'),
                                     ensure_ascii=True).encode()).hexdigest()


def rng_digest():
    import numpy as np
    import torch
    return hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state(),
        torch.random.get_rng_state().numpy().tobytes()), protocol=4)).hexdigest()


def source_admission(args):
    if platform.system() != 'Linux' or sys.version_info[:2] != (3, 8):
        raise RuntimeError('requires the original Linux Python3.8 environment')
    if sha(args.plan) != PLAN_SHA or sha(args.manifest) != MANIFEST_SHA:
        raise ValueError('frozen plan/manifest identity changed')
    if sha(Path(__file__).with_name('lossless_image_loader.py')) != CODEC_SHA:
        raise ValueError('codec identity changed')
    plan = json.loads(args.plan.read_bytes())
    manifest = json.loads(args.manifest.read_bytes())
    source_count = verify_files(args.work_root / 'author-source', plan['source_files'])
    input_count = verify_files(args.work_root / 'native-model-inputs', manifest['members'])
    for row in plan['path_bindings']:
        actual = (args.dataset_root / row['path']).resolve(strict=True)
        expected = (args.work_root / row['target']).resolve(strict=True)
        if actual != expected:
            raise ValueError('dataset binding changed: ' + row['path'])
    if source_count != 132 or input_count != 4402:
        raise ValueError('incomplete frozen source/input coverage')
    return {'source_files': source_count, 'input_members': input_count,
            'plan_sha256': PLAN_SHA, 'input_manifest_sha256': MANIFEST_SHA,
            'codec_sha256': CODEC_SHA}


def compare_batch(batch):
    from lossless_image_loader import encode_image, decode_image, _replace_image
    before = digest(batch)
    rng_before = rng_digest()
    start = time.monotonic()
    packed = _replace_image(batch, encode_image, packed=True)
    pack_seconds = time.monotonic() - start
    packet = packed['img'].data[0]
    start = time.monotonic()
    restored = _replace_image(packed, decode_image, packed=False)
    unpack_seconds = time.monotonic() - start
    if digest(restored) != before or digest(batch) != before:
        raise ValueError('complete batch bytes/layout or source batch changed')
    if rng_before != rng_digest():
        raise ValueError('transport consumed Python/NumPy/Torch RNG')
    if not all(restored[k] is batch[k] for k in batch if k != 'img'):
        raise ValueError('non-image batch field identity changed')
    return {'batch_sha256': before, 'all_fields_and_layout_byte_equal': True,
            'RNG_unchanged': True, 'non_image_objects_preserved': True,
            'image_shape': list(packet.shape), 'raw_bytes': packet.raw_bytes,
            'wire_bytes': len(packet.payload), 'codec': packet.codec,
            'pack_seconds': pack_seconds, 'unpack_seconds': unpack_seconds}


def run(args, report):
    report['source_admission'] = source_admission(args)
    sys.path.insert(0, str(args.work_root / 'author-source'))
    import numpy as np
    import torch
    import mmcv
    import mmdet
    if torch.__version__ != '1.13.0+cu116' or mmcv.__version__ != '1.7.1' or mmdet.__version__ != '2.28.2':
        raise RuntimeError('original frozen runtime versions required')
    import projects.mmdet3d_plugin
    from mmcv import Config
    from mmcv.parallel import collate
    from mmcv.runner import get_dist_info
    from mmdet.datasets import build_dataset
    from projects.mmdet3d_plugin.datasets.samplers import GroupInBatchSampler
    if get_dist_info() != (0, 1) or torch.cuda.is_initialized():
        raise RuntimeError('serial CPU boundary control must not join/initialize CUDA or distributed training')
    os.chdir(args.dataset_root)
    report['runtime'] = {'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'mmcv': mmcv.__version__, 'mmdet': mmdet.__version__}
    records = []
    for side in ['vehicle-side', 'infrastructure-side']:
        config = 'projects/configs/V2X-Seq-SPD-2hz/' + side + '/sparsecoop_v1-1_r50_544x960_bs6x8_800e.py'
        cfg = Config.fromfile(config)
        if (cfg.data.samples_per_gpu != 6 or cfg.data.workers_per_gpu != 24
                or cfg.fp16.loss_scale != 32.0 or cfg.runner.type != 'IterBasedRunner'):
            raise ValueError('original training configuration changed')
        for rank in range(8):
            random.seed(1337)
            np.random.seed(1337)
            torch.manual_seed(1337)
            dataset = build_dataset(cfg.data.train)
            # Original sampler code, explicit8-rank indices; no NCCL simulation.
            sampler = GroupInBatchSampler(dataset, 6, 8, rank, seed=1337)
            it = iter(sampler)
            requests = [next(it) for _ in range(4)]
            for batch_index, sample_requests in enumerate(requests):
                # Deterministic serial boundary input, not original worker RNG replay.
                random.seed(1337 + 24 * rank + batch_index)
                np.random.seed(1337 + 24 * rank + batch_index)
                torch.manual_seed(1337 + batch_index)
                request_sha = digest(sample_requests)
                start = time.monotonic()
                samples = [dataset[x] for x in sample_requests]
                if len(samples) != 6 or any(x is None for x in samples):
                    raise ValueError('original six-sample pipeline batch missing')
                batch = collate(samples, samples_per_gpu=6)
                pipeline_seconds = time.monotonic() - start
                row = dict(compare_batch(batch), side=side, sampler_rank=rank,
                    batch_index=batch_index, request_sha256=request_sha,
                    pipeline_and_collate_seconds=pipeline_seconds)
                if row['image_shape'] != [6, 1, 3, 544, 960]:
                    raise ValueError('original batch/shape changed')
                records.append(row)
                with (args.output / 'boundary-batches.jsonl').open('a') as f:
                    f.write(json.dumps(row, sort_keys=True) + '\n')
                print(json.dumps({'phase': 'full_pipeline_boundary_passed', 'side': side,
                    'rank': rank, 'batch': batch_index, 'completed_batches': len(records)}), flush=True)
                del samples, batch
                gc.collect()
            del it, sampler, dataset
            gc.collect()
    if len(records) != 64 or torch.cuda.is_initialized():
        raise ValueError('full boundary coverage incomplete or CUDA initialized')
    report.update(passed=True, batches=64, samples=384, records=records,
        full_frozen_dataset_pipeline_executed=True, batch_size=6,
        full_training_admitted=False, native_eight_rank_qualified=False,
        original_192_worker_concurrency_tested=False, model_step_run=False,
        worker_RNG_replay_claimed=False, OOM_fixed=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--work-root', type=Path, required=True)
    ap.add_argument('--dataset-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    for name in ['plan', 'manifest', 'work_root', 'dataset_root', 'output']:
        setattr(args, name, getattr(args, name).absolute())
    args.output.mkdir(exist_ok=False)
    started = time.monotonic()
    report = {'started_at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'serial full frozen pipeline boundary control; not training or192-worker qualification',
        'passed': False, 'entry_sha256': sha(__file__)}
    code = 1
    try:
        run(args, report)
        code = 0
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report.update(wall_seconds=time.monotonic() - started, process_cpu_seconds=time.process_time())
        (args.output / 'boundary-result.json').write_text(json.dumps(report, indent=2) + '\n')
    raise SystemExit(code)


if __name__ == '__main__':
    main()
