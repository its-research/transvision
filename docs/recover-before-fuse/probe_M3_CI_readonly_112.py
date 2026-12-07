"""Bounded CPU-only CI diagnosis, stdin on SSH112; no files written or replay."""
import contextlib
import gzip
import hashlib
import io
import json
import os
import platform
import resource
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

assert platform.system() == 'Linux'
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert sys.dont_write_bytecode
BASE = Path('/home/lbin/Desktop/eventtrack-cooptrack-runtime-20260911')
SOURCE = Path('/home/lbin/Desktop/transvision')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


started = time.monotonic()
plan_path = BASE / 'mechanism-diagnostics-20260912-v1/frozen-plan.json'
assert sha(plan_path) == '8b8874d43e5a6901c2288bbee780f96862b35412b9573225a0f89adf1e01ef4a'
plan = json.loads(plan_path.read_bytes())
for name, expected in plan['current_source_hashes'].items():
    assert sha(SOURCE / name) == expected, name
paths = [BASE / 'mechanism-diagnostics-20260912-v1/M3-seed-2027/diagnostics.jsonl.gz',
         BASE / 'M3-seed2027-controlled-preserved-plan-20261021/M3-seed-2027/diagnostics.jsonl.gz']
digests = ['798f895a5e30ff2f752353c46770d5e1c1f3889e501d2a2e41982210cd6e9469',
           '9ed3e4eca3755dfbd2dd310afe0029bbaff1fb401bee6e04c13c8579b5f4a666']
rows = []
for path, expected in zip(paths, digests):
    assert sha(path) == expected
    with gzip.open(path, 'rb') as stream:
        rows.append(json.loads(next(stream)))
old, current = rows
assert old['source_records'] == current['source_records']
sys.path.insert(0, str(SOURCE))
for name in ('transvision', 'transvision.models', 'transvision.models.event_track_v2x'):
    module = types.ModuleType(name)
    module.__path__ = [str(SOURCE.joinpath(*name.split('.')))]
    sys.modules[name] = module
import numpy as np
import torch
torch.set_num_threads(1)
assert not torch.cuda.is_initialized()
from transvision.models.event_track_v2x.detection_cache_v2 import DetectionCacheV2, load_manifest
from transvision.models.event_track_v2x.prediction_features import choose_candidates, wrap_angle
from transvision.models.event_track_v2x.tracking_v2 import physical_world, ci
from transvision.models.event_track_v2x.tracking_mechanisms_v2 import state_record
cache = BASE / 'tracking-validation-20260912/detection-cache-v2'
manifest, entries = load_manifest(cache, plan['cache_sha256'])
wanted = dict(zip(('vehicle-side', 'infrastructure-side'), old['source_frame_ids']))
selected = {}
for entry in entries:
    meta = json.loads((cache / entry['metadata']['path']).read_bytes())
    if wanted.get(meta['side']) == meta['frame_id'] and meta['sequence_id'] == old['sequence_id']:
        assert meta['side'] not in selected
        selected[meta['side']] = entry
assert len(selected) == 2
states = []
full_inputs = []
for index, side in enumerate(('vehicle-side', 'infrastructure-side')):
    frame = DetectionCacheV2.load(cache, selected[side])
    assert frame.digest() == old['source_cache_sha256'][index]
    chosen = choose_candidates(frame.raw_scores, dict(minimum_raw_score=.05, maximum_per_side=64))
    means, covariances = physical_world(frame, chosen, old['box_reference_timestamp_us'])
    references = [r for r in old['source_records'] if r['side'] == side]
    assert len(references) == len(chosen)
    for i, reference in enumerate(references):
        generated = state_record(means[i], covariances[i])
        assert all(generated[k] == reference[k] for k in generated), (side, i, 'source input mismatch')
    states.append((means, covariances))
    full_inputs.append({'side': side, 'entry': selected[side]})
weight = plan['config']['ci_weight']
assert weight == .5
results = []
for component_index in (1, 2):
    reference = old['nodes'][14]['components'][component_index]
    partner = reference['partner_selected_index']
    mean, covariance = states[0][0][14], states[0][1][14]
    other, other_cov = states[1][0][partner], states[1][1][partner]
    actual_mean, actual_cov = ci(mean, covariance, other, other_cov, weight)
    actual = state_record(actual_mean, actual_cov)
    # Instrument the same fixed-weight algebra separately, then prove that its
    # output matches the unchanged frozen ci() implementation exactly.
    aligned = np.array(other, dtype=float, copy=True)
    aligned[6] = mean[6] + float(wrap_angle(aligned[6] - mean[6]))
    inv_a, inv_b = np.linalg.inv(covariance), np.linalg.inv(other_cov)
    information = weight * inv_a + (1.0 - weight) * inv_b
    inv_information = np.linalg.inv(information)
    rhs = weight * inv_a @ mean + (1.0 - weight) * inv_b @ aligned
    result_mean = inv_information @ rhs
    result_mean[6] = wrap_angle(result_mean[6])
    result_cov = 0.5 * (inv_information + inv_information.T)
    assert np.array_equal(actual_mean, result_mean) and np.array_equal(actual_cov, result_cov)
    numeric = dict(mean_first=mean.tolist(), covariance_first=covariance.tolist(),
                   mean_second=other.tolist(), covariance_second=other_cov.tolist(),
                   aligned_second_mean=aligned.tolist(), information_first=inv_a.tolist(),
                   information_second=inv_b.tolist(), information=information.tolist(),
                   inverse_information=inv_information.tolist(), rhs=rhs.tolist(),
                   result_mean=result_mean.tolist(), result_covariance=result_cov.tolist())
    results.append(dict(component=component_index, partner=partner, output=actual,
                        matches_original=all(actual[k] == reference[k] for k in actual),
                        matches_current=all(actual[k] == current['nodes'][14]['components'][component_index][k] for k in actual),
                        original_covariance_sha256=reference['covariance_sha256'],
                        current_covariance_sha256=current['nodes'][14]['components'][component_index]['covariance_sha256'],
                        full_numeric_intermediates=numeric,
                        numeric_intermediates_sha256=hashlib.sha256(canon(numeric)).hexdigest()))
config_output = io.StringIO()
with contextlib.redirect_stdout(config_output):
    np.show_config()
try:
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
except ImportError:
    pools = None
assert not torch.cuda.is_initialized()
report = dict(checked_at=datetime.now(timezone.utc).isoformat(),
              scope='two fixed-weight CI components only; no tracker or model forward',
              python=sys.version, python_executable=sys.executable, numpy=np.__version__, torch=torch.__version__,
              environment={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NPY_DISABLE_CPU_FEATURES', 'CUDA_VISIBLE_DEVICES')},
              CPU_features=getattr(np.core._multiarray_umath, '__cpu_features__', None),
              numpy_configuration=config_output.getvalue(), thread_pools=pools,
              bound_source_SHA=plan['current_source_hashes'], input_diagnostic_sha256=digests,
              full_source_states_and_covariances_exact=True, cache_inputs=full_inputs,
              ci_weight=weight, results=results, elapsed_seconds=time.monotonic()-started,
              peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              CUDA_initialized=False, files_written=False, full_replay_executed=False,
              historical_environment_proven=False, strict_replay_acceptance=False)
print('CI_DIAGNOSTIC_JSON=' + json.dumps(report, allow_nan=False))
