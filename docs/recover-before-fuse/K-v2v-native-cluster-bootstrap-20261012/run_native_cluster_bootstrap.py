"""Complete native AMOTA/AMOTP paired cluster bootstrap candidate.

Input qualification and CPU/RAM/disk admission precede this entrypoint.
No existing output is resumed or failed native invocation automatically retried.
Each draw uses its exact ordered sequence indices and the unchanged backend.
"""
import argparse
from contextlib import closing, nullcontext
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import shutil

import numpy as np
from materialize_native_cluster_draw import materialize, snapshot_native_inputs, GT, PRED, SEQMAP
from native_draw_evidence import archive_draw, create_archive


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def read_bound(record):
    path = Path(record['path'])
    if sha(path) != record['sha256']:
        raise ValueError('bound input changed: ' + str(path))
    return json.loads(path.read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def descriptive_original_runs(rows):
    keys = ('AMOTA', 'AMOTP', 'sAMOTA')
    if len(rows) not in (1, 3) or any(set(row) != set(keys) for row in rows):
        raise ValueError('one deterministic or three original complete native metric runs required')
    values = np.asarray([[row[k] for k in keys] for row in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('finite original metrics required')
    return {key: {'mean': float(values[:, i].mean()),
                  'sample_std': float(values[:, i].std(ddof=1)) if len(rows) == 3 else None,
                  'original_run_count': len(rows)} for i, key in enumerate(keys)}


def staged_object_byte_floor(models, indices):
    """Exact copied object bytes; excludes logs, maps and filesystem overhead."""
    counts = np.bincount(indices.reshape(-1), minlength=9)
    total = 0
    for cohorts in models.values():
        for cohort in cohorts:
            base = Path(cohort['native_work'])
            for i, count in enumerate(counts):
                for role in (GT, PRED):
                    total += int(count) * (base / role / f'{i:04d}.txt').stat().st_size
    return total


def require_resource_admission(record, manifest_sha256):
    """Read the existing explicit CPU-only resource contract for a formal run."""
    admission = read_bound(record)
    if admission.get('approved') is not True or admission.get('manifest_sha256') != manifest_sha256:
        raise ValueError('manifest-bound execution/resource admission required')
    for key in ('CPU_quota', 'RAM_bytes', 'disk_budget_bytes', 'per_draw_timeout_seconds'):
        value = admission.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('explicit positive predeclared resource contract required: ' + key)
    if (admission.get('execution_route') not in ('qualified_A100_CPU_worker', 'SSH112_CPU')
            or admission.get('CUDA_disabled') is not True
            or admission.get('resource_limits_enforced_and_verified') is not True):
        raise ValueError('current-route CPU isolation and verified external limits required')
    return admission


def resource_receipt_binding(record, manifest_sha256):
    admission = require_resource_admission(record, manifest_sha256)
    return {'manifest_sha256':manifest_sha256,'admission_sha256':record['sha256'],
            'execution_route':admission['execution_route'],
            'per_draw_timeout_seconds':admission['per_draw_timeout_seconds']}


def execute(args):
    # These gates refer to externally reviewed evidence. Preparation does not
    # create qualification evidence or infer resource caps from observed costs.
    spec = read_bound({'path': args.manifest, 'sha256': args.manifest_sha256})
    if spec['fixture'] is not False or spec['kind'] != 'qualified_native_cluster_bootstrap_inputs_v1':
        raise ValueError('qualified full prediction cohorts required')
    admission = require_resource_admission(
        {'path': args.admission, 'sha256': args.admission_sha256}, args.manifest_sha256)
    plan = read_bound(spec['draws_plan'])
    if (plan['seed'], plan['draws'], plan['sequence_order'], plan['bit_generator']) != (
            1337, 10000, [f'{i:04d}' for i in range(9)], 'PCG64'):
        raise ValueError('frozen original paired sequence sampling required')
    directory = Path(spec['draws_plan']['path']).parent
    for name, digest in plan['files'].items():
        if sha(directory / name) != digest:
            raise ValueError('draw bytes changed')
    indices = np.load(directory / 'shared-sequence-draws.npy', allow_pickle=False)
    expected = np.random.Generator(np.random.PCG64(1337)).integers(
        0, 9, size=(10000, 9), dtype=np.int64)
    if indices.dtype != np.int64 or not np.array_equal(indices, expected):
        raise ValueError('shared draw stream differs')
    models = spec['models']
    if not models or spec['baseline'] not in models:
        raise ValueError('explicit paired baseline required')
    original_metrics = {}
    for name, cohorts in models.items():
        if not name.replace('_', '').replace('-', '').isalnum():
            raise ValueError('safe model name required')
        if [c['seed'] for c in cohorts] not in ([1337, 2027, 3407], [None]):
            raise ValueError('three trained seeds or one explicit deterministic run required')
        for cohort in cohorts:
            proof = read_bound(cohort['independent_prediction_admission'])
            if (proof.get('full_prediction_cohort_accepted') is not True
                    or proof.get('native_input_hashes') != cohort['native_input_hashes']):
                raise ValueError('complete independent prediction byte qualification required')
            for relative, digest in cohort['native_input_hashes'].items():
                if sha(Path(cohort['native_work']) / relative) != digest:
                    raise ValueError('qualified native source bytes changed')
            original = read_bound(cohort['original_native_metric_result'])
            if (proof.get('original_native_metric_result_sha256') != cohort['original_native_metric_result']['sha256']
                    or proof.get('original_native_metrics_independently_accepted') is not True):
                raise ValueError('original native metric result needs independent qualification')
            original_metrics.setdefault(name, []).append(original['metrics'])
        descriptive_original_runs(original_metrics[name])
    source = Path(spec['native_source'])
    wrapper = Path(spec['wrapper']['path'])
    if sha(wrapper) != spec['wrapper']['sha256']:
        raise ValueError('native wrapper changed')
    output = Path(args.output)
    share_inputs = getattr(args,'shared_native_inputs',False)
    archive_evidence = getattr(args,'archive_draw_evidence',False)
    if archive_evidence and not share_inputs:
        raise ValueError('archived draw evidence requires the private native input snapshot')
    staging_indices = np.arange(9,dtype=np.int64)[None,:] if share_inputs else indices
    object_byte_floor = staged_object_byte_floor(models, staging_indices)
    if object_byte_floor >= admission['disk_budget_bytes']:
        raise ValueError('staged object bytes alone exhaust approved disk budget')
    storage_parent = output.parent
    while not storage_parent.exists():
        storage_parent = storage_parent.parent
    if shutil.disk_usage(storage_parent).free <= object_byte_floor:
        raise ValueError('insufficient free disk even for staged object bytes')
    output.mkdir(parents=True, exist_ok=False)
    runner_hash = sha(__file__)
    staging_source = Path(materialize.__code__.co_filename)
    staging_hash = sha(staging_source)
    archive_source = Path(archive_draw.__code__.co_filename)
    archive_hash = sha(archive_source) if archive_evidence else None
    evidence_archives = {}
    write_new(output / 'invocation.json', {
        'manifest_sha256': args.manifest_sha256, 'draw_plan_sha256': spec['draws_plan']['sha256'],
        'runner_sha256': runner_hash, 'staging_source_sha256': staging_hash,
        'numpy_version': np.__version__, 'automatic_retry': False,
        'staged_object_byte_floor': object_byte_floor,
        'shared_native_inputs': share_inputs,
        'archived_draw_evidence': archive_evidence,
        'archive_source_sha256': archive_hash,
        'storage_floor_excludes_logs_maps_filesystem_overhead': True,
        'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    env = dict(os.environ, NUMBA_DISABLE_JIT='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLCONFIGDIR=str(output / 'mpl'), CUDA_VISIBLE_DEVICES='')
    metrics = ('AMOTA', 'AMOTP', 'sAMOTA')
    distributions = {name: np.empty((len(models[name]), 10000, 3), dtype=np.float64) for name in models}
    for name, cohorts in models.items():
        for seed_index, cohort in enumerate(cohorts):
            base = Path(cohort['native_work'])
            if share_inputs:
                snapshot = output / '_shared_native_inputs' / name / str(cohort['seed'])
                snapshot_native_inputs(base, snapshot, cohort['native_input_hashes'])
                base = snapshot
            seed_root = output / name / str(cohort['seed'])
            context = closing(create_archive(seed_root/'draw-evidence.sqlite3')) if archive_evidence else nullcontext()
            with context as archive:
                for draw_index, draw in enumerate(indices):
                    work = output / name / str(cohort['seed']) / f'{draw_index:05d}'
                    receipt = materialize(base, work, [int(i) for i in draw],
                                          cohort['native_input_hashes'], link_objects=share_inputs)
                    command = [spec['python'], str(wrapper), '--backend', '--source', str(source),
                               '--output', str(work)]
                    write_new(work / 'native-invocation.json', {'command': command,
                        'timeout_seconds': admission['per_draw_timeout_seconds'],
                        'automatic_retry': False})
                    try:
                        run = subprocess.run(command, env=env, text=True, capture_output=True,
                                             timeout=admission['per_draw_timeout_seconds'])
                    except subprocess.TimeoutExpired:
                        write_new(work / 'failure.json', {'kind': 'observation_timeout',
                            'automatic_retry': False, 'acceptance': False})
                        raise
                    (work / 'native.log').write_text(run.stdout + '\n' + run.stderr)
                    if run.returncode:
                        write_new(work / 'failure.json', {'exit_code': run.returncode,
                            'automatic_retry': False, 'acceptance': False})
                        raise RuntimeError('native draw failed; preserved: ' + str(work))
                    result = json.loads((work / 'backend-result.json').read_text())['metrics']
                    if set(result) != set(metrics) or not all(math.isfinite(result[k]) for k in metrics):
                        raise ValueError('complete finite native metrics required')
                    for copied in receipt['copies']:
                        copied_path = work / copied['role'] / f"{copied['slot']:04d}.txt"
                        if sha(copied_path) != copied['sha256']:
                            raise ValueError('native invocation changed staged sequence bytes')
                    if sha(work / SEQMAP) != receipt['draw_seqmap_sha256']:
                        raise ValueError('native invocation changed sequence map')
                    distributions[name][seed_index, draw_index] = [result[k] for k in metrics]
                    write_new(work / 'draw-result-binding.json', {
                        'staging_sha256': sha(work / 'cluster-draw-staging.json'),
                        'backend_result_sha256': sha(work / 'backend-result.json'),
                        'log_sha256': sha(work / 'native.log'), 'metrics': result})
                    if archive is not None:
                        archive_draw(archive, draw_index, work, base, receipt)
                    print(json.dumps({'model': name, 'seed': cohort['seed'],
                        'completed_draws': draw_index + 1, 'total_draws': 10000}), flush=True)
            if archive_evidence:
                evidence = seed_root/'draw-evidence.sqlite3'
                evidence_archives[str(evidence.relative_to(output))] = sha(evidence)
    if (sha(__file__) != runner_hash or sha(staging_source) != staging_hash
            or (archive_evidence and sha(archive_source) != archive_hash)
            or sha(wrapper) != spec['wrapper']['sha256']):
        raise ValueError('execution source changed during bootstrap')
    read_bound({'path': args.manifest, 'sha256': args.manifest_sha256})
    read_bound({'path': args.admission, 'sha256': args.admission_sha256})
    read_bound(spec['draws_plan'])
    for filename, digest in plan['files'].items():
        if sha(directory / filename) != digest:
            raise ValueError('shared draw bytes changed during bootstrap')
    for cohorts in models.values():
        for cohort in cohorts:
            read_bound(cohort['independent_prediction_admission'])
            read_bound(cohort['original_native_metric_result'])
            for relative, digest in cohort['native_input_hashes'].items():
                if sha(Path(cohort['native_work']) / relative) != digest:
                    raise ValueError('qualified original bytes changed during bootstrap')
    means = {name: values.mean(axis=0) for name, values in distributions.items()}
    baseline = means[spec['baseline']]
    summaries = {}
    for name, values in means.items():
        interval = np.quantile(values, [.025, .975], axis=0, method='linear')
        difference = np.quantile(values - baseline, [.025, .975], axis=0, method='linear')
        original_point = descriptive_original_runs(original_metrics[name])
        baseline_point = descriptive_original_runs(original_metrics[spec['baseline']])
        summaries[name] = {'original_seed_descriptive': original_point,
                          'paired_point_difference': {key: original_point[key]['mean'] - baseline_point[key]['mean']
                                                      for key in metrics},
                          'model_mean_draw_interval': dict(zip(metrics, interval.T.tolist())),
                          'paired_difference_interval': dict(zip(metrics, difference.T.tolist()))}
        with (output / (name + '-native-draws.npy')).open('xb') as stream:
            np.save(stream, distributions[name], allow_pickle=False)
    write_new(output / 'bootstrap-result.json', {'summaries': summaries,
        'seed': 1337, 'draws': 10000, 'paired_unit': 'whole sequence',
        'all_native_metrics_recomputed': True, 'independent_result_acceptance': False,
        'draw_evidence_archives': evidence_archives,
        'full_K_acceptance': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--admission', required=True)
    p.add_argument('--admission-sha256', required=True)
    p.add_argument('--shared-native-inputs', action='store_true')
    p.add_argument('--archive-draw-evidence', action='store_true')
    execute(p.parse_args())
