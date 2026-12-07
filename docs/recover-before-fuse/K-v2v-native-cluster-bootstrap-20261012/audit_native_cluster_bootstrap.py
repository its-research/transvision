"""Independent full-byte and statistical arithmetic audit of native draws.

This auditor does not claim independent per-frame matching reconstruction.
That qualification must be supplied separately for the prediction/metric inputs.
"""
import argparse
from contextlib import closing, nullcontext
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zlib
import numpy as np

METRICS = ('AMOTA', 'AMOTP', 'sAMOTA')
ROLES = ('AB3DMOT/scripts/KITTI/v2v4real_val_label',
         'AB3DMOT/results/v2v4real/rbf_vehicle/data_0')
SEQMAP = 'AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def bound(record):
    p = Path(record['path'])
    if sha(p) != record['sha256']:
        raise ValueError('input hash mismatch: ' + str(p))
    return json.loads(p.read_text())


def close(actual, expected):
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError('independent statistical recomputation differs')


def evidence_bytes(archive, index, name):
    row = archive.execute('SELECT sha256,payload FROM evidence WHERE draw=? AND path=?',
                          (index,str(name))).fetchone()
    if row is None:
        raise ValueError('archived evidence file missing')
    expected, payload = row
    raw = zlib.decompress(payload)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('archived evidence bytes changed')
    return raw


def audit_staged_draw(work, indices, hashes, original_map, snapshot=None, archive=None, index=None):
    if archive is not None and snapshot is None:
        raise ValueError('archived draws require the independently verified native input snapshot')
    def read(name):
        return evidence_bytes(archive,index,name) if archive is not None else (work/name).read_bytes()

    staging = json.loads(read('cluster-draw-staging.json'))
    if staging['indices'] != indices:
        raise ValueError('unpaired draw mapping')
    if staging['input_hashes'] != hashes or len(staging['copies']) != 18:
        raise ValueError('staged input coverage differs')
    if snapshot and staging.get('object_storage') != 'private_readonly_snapshot_hardlinks':
        raise ValueError('shared input binding missing')
    expected_copies, expected_map = [], []
    for slot, original in enumerate(indices):
        fields = original_map[original].split()
        fields[0] = f'{slot:04d}'
        expected_map.append(' '.join(fields))
        for role in ROLES:
            source = f'{role}/{original:04d}.txt'
            digest = hashes[source]
            staged = snapshot/source if archive is not None else work / role / f'{slot:04d}.txt'
            if staged.is_symlink() or sha(staged) != digest:
                raise ValueError('staged object rows changed')
            if archive is None and snapshot and not staged.samefile(snapshot / source):
                raise ValueError('staged slot points outside its declared snapshot file')
            expected_copies.append({'slot': slot, 'original_sequence': original,
                                    'role': role, 'sha256': digest})
    if staging['copies'] != expected_copies:
        raise ValueError('staged slot identity differs')
    map_bytes = ('\n'.join(expected_map) + '\n').encode()
    staged_map = read(SEQMAP)
    if staged_map != map_bytes or hashlib.sha256(staged_map).hexdigest() != staging['draw_seqmap_sha256']:
        raise ValueError('staged frame bounds differ')


def audit(root, manifest, manifest_sha256, output):
    root = Path(root)
    spec = bound({'path': manifest, 'sha256': manifest_sha256})
    invocation = json.loads((root / 'invocation.json').read_text())
    if invocation['manifest_sha256'] != manifest_sha256:
        raise ValueError('run manifest differs')
    plan = bound(spec['draws_plan'])
    if invocation.get('draw_plan_sha256') != spec['draws_plan']['sha256']:
        raise ValueError('invoked draw plan differs')
    draws_root = Path(spec['draws_plan']['path']).parent
    for name, digest in plan['files'].items():
        if sha(draws_root / name) != digest:
            raise ValueError('frozen draws differ')
    indices = np.load(draws_root / 'shared-sequence-draws.npy', allow_pickle=False)
    if indices.shape != (10000, 9) or plan['seed'] != 1337 or plan['draws'] != 10000:
        raise ValueError('full frozen draw scope required')
    expected = np.random.Generator(np.random.PCG64(1337)).integers(0, 9, size=(10000, 9))
    if not np.array_equal(indices, expected):
        raise ValueError('frozen draws differ from declared random stream')
    summary = json.loads((root / 'bootstrap-result.json').read_text())
    if set(summary['summaries']) != set(spec['models']):
        raise ValueError('model summary coverage differs')
    arrays, originals, bindings, cohort_bindings = {}, {}, [], []
    archived = invocation.get('archived_draw_evidence',False)
    archives = summary.get('draw_evidence_archives',{})
    checked_archives = {}
    for model, cohorts in spec['models'].items():
        seeds = [c['seed'] for c in cohorts]
        if seeds not in ([1337, 2027, 3407], [None]):
            raise ValueError('original seed coverage differs')
        array_file = root / (model + '-native-draws.npy')
        with array_file.open('rb') as stream:
            raw = stream.read()
        array_hash = hashlib.sha256(raw).hexdigest()
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        if (array.shape != (len(seeds), 10000, 3) or array.dtype != np.float64
                or not np.isfinite(array).all()):
            raise ValueError('full finite seed/draw metrics required')
        originals[model] = []
        for seed_index, cohort in enumerate(cohorts):
            base = Path(cohort['native_work'])
            hashes = cohort['native_input_hashes']
            proof = bound(cohort['independent_prediction_admission'])
            if (proof.get('full_prediction_cohort_accepted') is not True
                    or proof.get('native_input_hashes') != hashes
                    or proof.get('original_native_metrics_independently_accepted') is not True
                    or proof.get('original_native_metric_result_sha256') != cohort['original_native_metric_result']['sha256']):
                raise ValueError('independent cohort and original metric qualification missing')
            required = {SEQMAP} | {f'{role}/{i:04d}.txt' for role in ROLES for i in range(9)}
            if set(hashes) != required or any(sha(base / p) != hashes[p] for p in required):
                raise ValueError('original cohort bytes differ')
            snapshot = None
            if invocation.get('shared_native_inputs', False):
                snapshot = root / '_shared_native_inputs' / model / str(cohort['seed'])
                for relative in required:
                    path = snapshot / relative
                    if (path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o222
                            or (base / relative).samefile(path) or sha(path) != hashes[relative]):
                        raise ValueError('private read-only snapshot differs')
            original_map = (base / SEQMAP).read_text().splitlines()
            if len(original_map) != 9 or [r.split()[0] for r in original_map] != [f'{i:04d}' for i in range(9)]:
                raise ValueError('original sequence map differs')
            originals[model].append(bound(cohort['original_native_metric_result'])['metrics'])
            seed_root = root / model / str(cohort['seed'])
            if archived:
                archive_path = seed_root/'draw-evidence.sqlite3'
                rel = str(archive_path.relative_to(root))
                if snapshot is None or archive_path.is_symlink() or sha(archive_path)!=archives.get(rel):
                    raise ValueError('draw evidence archive identity differs')
                checked_archives[rel] = archives[rel]
                context = closing(sqlite3.connect(archive_path.resolve().as_uri()+'?mode=ro',uri=True))
            else:
                context = nullcontext()
            with context as archive:
                if archive is not None:
                    ids = [r[0] for r in archive.execute('SELECT DISTINCT draw FROM evidence ORDER BY draw')]
                    if ids!=list(range(10000)):
                        raise ValueError('archived draw set differs from the frozen plan')
                for draw_index in range(10000):
                    work = root / model / str(cohort['seed']) / f'{draw_index:05d}'
                    if (work / 'failure.json').exists():
                        raise ValueError('failed native invocation remains')
                    if archive is not None and work.exists():
                        raise ValueError('unarchived draw evidence remains')
                    def read(name):
                        return evidence_bytes(archive,draw_index,name) if archive is not None else (work/name).read_bytes()

                    receipt = json.loads(read('draw-result-binding.json'))
                    for filename, key in [('backend-result.json', 'backend_result_sha256'),
                                          ('native.log', 'log_sha256'),
                                          ('cluster-draw-staging.json', 'staging_sha256')]:
                        if hashlib.sha256(read(filename)).hexdigest() != receipt[key]:
                            raise ValueError('draw artifact changed')
                    audit_staged_draw(work,indices[draw_index].tolist(),hashes,original_map,snapshot,archive,draw_index)
                    metrics = json.loads(read('backend-result.json'))['metrics']
                    if set(metrics) != set(METRICS) or receipt['metrics'] != metrics:
                        raise ValueError('native metric binding differs')
                    native_values = np.asarray([metrics[k] for k in METRICS], dtype=np.float64)
                    if array[seed_index, draw_index].tobytes() != native_values.tobytes():
                        raise ValueError('draw distribution differs from native results')
            cohort_bindings.append(dict(model=model,seed=cohort['seed'],seed_index=seed_index,
                native_input_set_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                formal_metric_receipt_sha256=cohort['original_native_metric_result']['sha256'],
                distribution=dict(path=str(array_file.resolve()),sha256=array_hash),
                draw_count=10000))
        arrays[model] = array.mean(axis=0)
        if sha(array_file) != array_hash:
            raise ValueError('draw distribution changed during audit')
        bindings.append({'path': str(array_file), 'sha256': array_hash,
                         'original_runs': len(seeds), 'native_draws': len(seeds) * 10000})
    if archives!=checked_archives or any(sha(root/k)!=v for k,v in checked_archives.items()):
        raise ValueError('draw evidence archive set or bytes changed')
    baseline = spec['baseline']
    for model, mean_draws in arrays.items():
        reported = summary['summaries'][model]
        point = np.asarray([[row[k] for k in METRICS] for row in originals[model]], dtype=np.float64)
        baseline_point = np.asarray([[row[k] for k in METRICS] for row in originals[baseline]], dtype=np.float64)
        if not np.isfinite(point).all() or not np.isfinite(baseline_point).all():
            raise ValueError('nonfinite original metrics')
        interval = np.percentile(mean_draws, [2.5, 97.5], axis=0, method='linear')
        delta_interval = np.percentile(mean_draws - arrays[baseline], [2.5, 97.5], axis=0, method='linear')
        for j, key in enumerate(METRICS):
            close(reported['original_seed_descriptive'][key]['mean'], point[:, j].mean())
            if len(point) == 1:
                if reported['original_seed_descriptive'][key]['sample_std'] is not None:
                    raise ValueError('invented deterministic replicate variation')
            else:
                close(reported['original_seed_descriptive'][key]['sample_std'], point[:, j].std(ddof=1))
            close(reported['paired_point_difference'][key], point[:, j].mean() - baseline_point[:, j].mean())
            close(reported['model_mean_draw_interval'][key], interval[:, j])
            close(reported['paired_difference_interval'][key], delta_interval[:, j])
    result = {'kind': 'full_native_cluster_bootstrap_byte_and_arithmetic_audit_v1',
              'manifest_sha256': manifest_sha256, 'summary_sha256': sha(root / 'bootstrap-result.json'),
              'auditor_sha256': sha(__file__), 'distributions': bindings,
              'frozen_draws_plan_sha256': spec['draws_plan']['sha256'],
              'cohort_distributions': cohort_bindings,
              'draw_evidence_archives': checked_archives,
              'full_10000_paired_draw_byte_and_arithmetic_readback': True,
              'independent_per_frame_matching_reconstructed': False,
              'full_K_acceptance': False}
    with Path(output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.manifest, args.manifest_sha256, args.output)))
