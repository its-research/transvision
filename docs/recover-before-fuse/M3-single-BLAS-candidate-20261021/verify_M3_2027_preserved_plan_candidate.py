"""Strict terminal single-run byte check; no metric or historical-cause claims."""
import argparse
import hashlib
import json
from pathlib import Path

from run_M3_2027_preserved_plan_candidate import PLAN_SHA, ENTRY_SHA, TARGET
import run_M3_2027_preserved_plan_candidate as producer

EXPECTED = {
    'predictions.jsonl': 'c6d7b046b65f45d76197c4a37e2af30f2161844066f0c959b7c2955941a1cc0f',
    'association.jsonl': '11e350c661a5d91eba2ccfe1b43ad5031fe0eaa6a200f6d7fa382e720cbab7c7',
    'diagnostics.jsonl.gz': '798f895a5e30ff2f752353c46770d5e1c1f3889e501d2a2e41982210cd6e9469',
}


def sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError('regular artifact required: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(root):
    manifest = root.with_name(root.name + '-attempt.json')
    record_paths = [manifest, root / 'summary.json', root / 'frozen-plan.json',
                    root / TARGET['run_id'] / 'receipt.json']
    before = {str(p): sha(p) for p in record_paths}
    attempt, summary, plan, receipt = [json.loads(p.read_bytes()) for p in record_paths]
    runtime_path = root.with_name(root.name + '-runtime.json')
    before[str(runtime_path)] = sha(runtime_path)
    runtime = json.loads(runtime_path.read_bytes())
    check_runtime_binding(attempt, runtime, before[str(manifest)])
    record_paths.append(runtime_path)
    post_runtime_path = root.with_name(root.name + '-runtime-after.json')
    before[str(post_runtime_path)] = sha(post_runtime_path)
    post_runtime = json.loads(post_runtime_path.read_bytes())
    check_runtime_binding(attempt, post_runtime, before[str(manifest)])
    record_paths.append(post_runtime_path)
    for key in ('numpy_version', 'torch_version', 'numpy_CPU_features', 'thread_pool_library_sha256'):
        if runtime.get(key) != post_runtime.get(key):
            raise ValueError('runtime changed during replay: ' + key)
    if attempt['target'] != TARGET or attempt['original_entry_sha256'] != ENTRY_SHA:
        raise ValueError('attempt identity differs')
    if attempt['registered_plan_sha256'] != PLAN_SHA or before[str(record_paths[2])] != PLAN_SHA:
        raise ValueError('registered plan differs')
    if summary['status'] != 'completed' or set(summary['runs']) != {TARGET['run_id']}:
        raise ValueError('single full run not completed')
    if summary['plan_sha256'] != PLAN_SHA or summary['runs'][TARGET['run_id']] != receipt:
        raise ValueError('terminal receipt binding differs')
    if (receipt['frames'] != 3316 or receipt['sequences'] != 21
            or len(receipt['sequence_commits']) != 21 or receipt['run_id'] != TARGET['run_id']
            or receipt['weights_unchanged'] is not True):
        raise ValueError('full frozen cohort missing')
    if (root / 'failure.json').exists():
        raise ValueError('failure artifact present; inspect preserved attempt')
    field = {'predictions.jsonl': 'predictions_sha256', 'association.jsonl': 'association_sha256',
             'diagnostics.jsonl.gz': 'diagnostics_gzip_sha256'}
    verified = {}
    for name, expected in EXPECTED.items():
        path = root / TARGET['run_id'] / name
        actual = sha(path)
        if actual != expected or receipt[field[name]] != actual:
            raise ValueError('original strict bytes differ: ' + name)
        verified[name] = dict(sha256=actual, bytes=path.stat().st_size)
    if before != {str(p): sha(p) for p in record_paths}:
        raise ValueError('terminal records changed during readback')
    return dict(strict_original_stream_bytes_equal=True, files=verified,
                records_sha256=before, original_failure_preserved=True,
                historical_CPU_dispatch_proven=False, metric_engines_reexecuted=False,
                complete_stage1_acceptance=False)


def check_runtime_binding(attempt, runtime, attempt_sha):
    if attempt.get('numerical_thread_environment') != producer.THREAD_ENV:
        raise ValueError('attempt thread environment differs')
    if runtime.get('numerical_thread_environment') != producer.THREAD_ENV:
        raise ValueError('actual thread environment differs')
    producer.check_pools(runtime.get('thread_pools', []))
    pins = runtime.get('thread_pool_library_sha256', {})
    if set(pins) != {p['filepath'] for p in runtime['thread_pools']} or any(
            len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in pins.values()):
        raise ValueError('thread pool library hashes missing or invalid')
    if runtime.get('torch_threads') != 1 or runtime.get('CUDA_initialized') is not False:
        raise ValueError('unexpected runtime thread/CUDA state')
    if attempt.get('wrapper_sha256') != sha(Path(producer.__file__)):
        raise ValueError('reviewed wrapper identity differs')
    if runtime.get('attempt_sha256') != attempt_sha:
        raise ValueError('runtime observation is not bound to this attempt')
    for key in ('observed_at', 'numpy_version', 'torch_version'):
        if not isinstance(runtime.get(key), str) or not runtime[key]:
            raise ValueError('runtime observation missing: ' + key)
    features = runtime.get('numpy_CPU_features')
    if features is None:
        if not runtime.get('CPU_features_unavailable_reason'):
            raise ValueError('CPU feature observation or unavailable reason missing')
    elif not isinstance(features, dict) or not features or any(type(v) is not bool for v in features.values()):
        raise ValueError('invalid CPU feature observation')
    if type(runtime.get('CUDA_initialized')) is not bool:
        raise ValueError('CUDA initialization observation missing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    result = verify(args.root)
    with args.report.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
