"""Software-only controls; no model, NumPy computation, SSH or replay."""
import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import run_M3_2027_preserved_plan_candidate as producer
import verify_M3_2027_preserved_plan_candidate as verifier


def main():
    reference_path = Path(__file__).parents[1] / 'M3-CI-readonly-diagnostic-112-result-20261021.json'
    reference = json.loads(reference_path.read_bytes())
    attempt = dict(wrapper_sha256=verifier.sha(Path(producer.__file__)),
                   numerical_thread_environment=producer.THREAD_ENV)
    runtime = dict(attempt_sha256='a' * 64, observed_at=reference['checked_at'],
                   numpy_version=reference['numpy'], torch_version=reference['torch'],
                   numpy_CPU_features=reference['CPU_features'], CUDA_initialized=False,
                   torch_threads=1, numerical_thread_environment=producer.THREAD_ENV,
                   thread_pools=reference['thread_pools'],
                   # Synthetic hashes exercise record shape, not library acceptance.
                   thread_pool_library_sha256={p['filepath']: 'b' * 64 for p in reference['thread_pools']})
    verifier.check_runtime_binding(attempt, runtime, 'a' * 64)
    cases = {}
    for label, mutate in [
        ('missing_pools', lambda r: r.update(thread_pools=[])),
        ('numpy_multithread', lambda r: r['thread_pools'][0].update(num_threads=16)),
        ('other_pool_multithread', lambda r: r['thread_pools'][-1].update(num_threads=2)),
        ('missing_library_hashes', lambda r: r.update(thread_pool_library_sha256={})),
        ('cuda_initialized', lambda r: r.update(CUDA_initialized=True)),
        ('torch_multithread', lambda r: r.update(torch_threads=2)),
        ('wrong_attempt', lambda r: r.update(attempt_sha256='c' * 64)),
        ('missing_environment', lambda r: r.update(numerical_thread_environment={})),
    ]:
        altered = copy.deepcopy(runtime)
        mutate(altered)
        try:
            verifier.check_runtime_binding(attempt, altered, 'a' * 64)
        except ValueError:
            cases[label] = 'rejected'
        else:
            raise AssertionError(label)
    env = dict(producer.THREAD_ENV, CUDA_VISIBLE_DEVICES='', NPY_DISABLE_CPU_FEATURES='')
    with patch.dict(os.environ, env, clear=True):
        producer.check_environment()
    for label, key, value in [('inherited_threads', 'OPENBLAS_NUM_THREADS', '16'),
                              ('gpu_visible', 'CUDA_VISIBLE_DEVICES', '0'),
                              ('changed_dispatch', 'NPY_DISABLE_CPU_FEATURES', 'AVX512F')]:
        with patch.dict(os.environ, dict(env, **{key: value}), clear=True):
            try:
                producer.check_environment()
            except ValueError:
                cases[label] = 'rejected'
            else:
                raise AssertionError(label)
    result = dict(software_controls_only=True, rejected=cases, accepted_single_thread_fixture=True,
                  synthetic_library_hashes_not_admission=True, scientific_acceptance=False,
                  reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
