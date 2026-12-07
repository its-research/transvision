"""Undeployed single-run candidate; preserve the registered diagnostic plan.

This does not grant retry authorization or replace independent byte acceptance.
All original model loading, source/input gates and numerical operations remain.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import datetime

ENTRY_SHA = '348d1e26eb810120fceafa6df8292b0de444ff86a1f1ec12d67adaf13c03c283'
PLAN_SHA = '8b8874d43e5a6901c2288bbee780f96862b35412b9573225a0f89adf1e01ef4a'
TARGET = dict(run_id='M3-seed-2027', mode='M3', seed=2027, deterministic_control=False)


def runtime_observation(module, attempt_sha):
    features = getattr(module.np.core._multiarray_umath, '__cpu_features__', None)
    return dict(attempt_sha256=attempt_sha,
                observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                numpy_version=str(module.np.__version__),
                torch_version=str(module.torch.__version__),
                numpy_CPU_features=None if features is None else
                    {str(k): bool(v) for k, v in features.items()},
                CPU_features_unavailable_reason=None if features is not None else
                    'NumPy runtime does not expose __cpu_features__',
                CUDA_initialized=module.torch.cuda.is_initialized(),
                scope='Current imported runtime only; not historical dispatch proof')


def checked_plan(generated, original_bytes):
    if hashlib.sha256(original_bytes).hexdigest() != PLAN_SHA:
        raise ValueError('original registered plan SHA differs')
    original = json.loads(original_bytes)
    if generated.get('runs') != [TARGET] or TARGET not in original.get('runs', []):
        raise ValueError('unexpected execution scope')
    # Compare the producer's serialized representation: integer seed keys and
    # tuples become JSON string keys and arrays in the original writer too.
    proposed = json.loads(json.dumps(generated, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False))
    proposed['runs'] = original['runs']
    if proposed != original:
        keys = sorted(k for k in set(proposed) | set(original)
                      if proposed.get(k) != original.get(k))
        raise ValueError('non-scope registered plan changes: ' + ', '.join(keys))
    return original_bytes


def execute(args):
    entry = args.source_root / 'tools/event_track_v2x/run_mechanism_diagnostics_v2.py'
    if hashlib.sha256(entry.read_bytes()).hexdigest() != ENTRY_SHA:
        raise ValueError('original entry SHA differs')
    original_bytes = args.registered_plan.read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != PLAN_SHA:
        raise ValueError('original registered plan SHA differs')
    manifest = args.output.with_name(args.output.name + '-attempt.json')
    runtime_record = args.output.with_name(args.output.name + '-runtime.json')
    if args.output.exists() or manifest.exists() or runtime_record.exists():
        raise FileExistsError('attempt output already exists')
    # Record dispatch configuration before importing the original NumPy producer.
    metadata = dict(kind='controlled_single_M3_attempt', target=TARGET,
                    original_entry_sha256=ENTRY_SHA, registered_plan_sha256=PLAN_SHA,
                    wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    NPY_DISABLE_CPU_FEATURES=os.environ.get('NPY_DISABLE_CPU_FEATURES'),
                    CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    python=sys.version, strict_original_failure_preserved=True,
                    independent_acceptance=False)
    with manifest.open('x') as stream:
        json.dump(metadata, stream, indent=2)
        stream.write('\n')
    spec = importlib.util.spec_from_file_location('original_M3_producer', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with runtime_record.open('x') as stream:
        json.dump(runtime_observation(module, hashlib.sha256(manifest.read_bytes()).hexdigest()),
                  stream, indent=2)
        stream.write('\n')
    module.RUNS = [dict(TARGET)]
    original_writer = module.write_json
    def write_with_registered_plan(path, value):
        if Path(path) == args.output / 'frozen-plan.json':
            preserved = checked_plan(value, original_bytes)
            with Path(path).open('xb') as stream:
                stream.write(preserved)
        else:
            original_writer(path, value)
    module.write_json = write_with_registered_plan
    module.run(args)
    assert (args.output / 'frozen-plan.json').read_bytes() == original_bytes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'registered-plan', 'validation-root', 'checkpoints', 'calibration', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    execute(parser.parse_args())
