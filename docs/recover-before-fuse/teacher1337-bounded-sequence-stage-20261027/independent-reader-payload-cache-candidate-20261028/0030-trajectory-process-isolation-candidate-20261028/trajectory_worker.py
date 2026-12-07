"""Run the original full trajectory oracle once in a fresh Python process.

The parent remains responsible for original input, storage, model and five other
oracle gates, cross-oracle consistency, final factors and the final receipt.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

R = Path('/Volumes/Data/test/recover-before-fuse')
PROGRESS = 'RBF_TRAJECTORY_PROGRESS='


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pinned_json(path, expected):
    if sha(path) != expected:
        raise ValueError('pinned metadata SHA differs')
    return json.loads(Path(path).read_bytes())


def verify_sources(manifest):
    for name, spec in manifest['files'].items():
        path = R / name
        if not path.is_file() or path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('frozen source differs: ' + name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--database', type=Path, required=True)
    p.add_argument('--database-sha256', required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--contract-sha256', required=True)
    p.add_argument('--source-manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if sys.flags.optimize or sys.platform != 'linux' or sys.version_info[:2] != (3, 12):
        raise ValueError('original qualified Linux Python 3.12 with assertions required')
    contract = pinned_json(args.contract, args.contract_sha256)
    if (contract['kind'] != 'real_teacher_sequence0030_payload_cache_first_numeric_contract_v1' or
            contract['sequence_id'] != '0030' or contract['expected_events'] != 148 or
            contract['trajectory_isolation']['worker_sha256'] != sha(__file__)):
        raise ValueError('trajectory worker contract or source differs')
    source_spec = contract['metadata']['sources']
    if source_spec['sha256'] != args.source_manifest_sha256:
        raise ValueError('frozen source manifest binding differs')
    manifest = pinned_json(Path('/job') / source_spec['name'], source_spec['sha256'])
    sealed_spec = contract['metadata']['sealed']
    sealed = pinned_json(Path('/job') / sealed_spec['name'], sealed_spec['sha256'])
    if sealed['decoded_sha256'] != args.database_sha256:
        raise ValueError('trajectory database differs from original compact source')
    verify_sources(manifest)
    for name, spec in contract['reader_sources'].items():
        path = Path('/runtime') / name
        if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('reader source differs: ' + name)
    sys.path.insert(0, '/runtime')
    from compact_teacher_oracle_adapter import bind_compact_sqlite
    folder = R / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('isolated_frozen_final_teacher_acceptor',
                                                  folder / 'accept_final_refit_capacity_teacher.py')
    acceptor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acceptor)
    driver, refs = acceptor.modules()
    if (refs['fresh'].ATOL != 1e-8 or refs['fresh'].RTOL != 1e-8 or
            refs['cache203'].ATOL != 1e-8 or refs['cache203'].RTOL != 1e-8 or
            refs['trajectory'].numeric.ATOL != 1e-8 or refs['trajectory'].numeric.RTOL != 1e-8):
        raise ValueError('original independent tolerance differs')
    modules = [refs[k] for k in ('cache203', 'fresh', 'action', 'trajectory')]
    modules += [sys.modules[k] for k in ('teacher_structure', 'teacher_causal')]
    pins = [(module, manifest['files'][str(Path(module.__file__).relative_to(R))]['sha256'])
            for module in modules]
    if 'torch' in sys.modules:
        raise ValueError('independent trajectory unexpectedly imported torch')

    def progress(value):
        print(PROGRESS + json.dumps(value, allow_nan=False, separators=(',', ':')), flush=True)

    with bind_compact_sqlite(args.database, args.database_sha256, pins) as transport:
        # This exact frozen function must process all 148 original events once;
        # no event sharding, cached target report or production decoder is used.
        result = refs['trajectory'].verify_database(args.database, args.database_sha256, progress=progress)
        opens = transport.open_count
        if opens < 1:
            raise ValueError('trajectory did not use the pinned read-only SQLite transport')
    if (result['events'] != contract['expected_events'] or
            result['database_sha256'] != args.database_sha256 or 'torch' in sys.modules):
        raise ValueError('complete trajectory result binding differs')
    verify_sources(manifest)
    if sha(args.contract) != args.contract_sha256 or sha(__file__) != contract['trajectory_isolation']['worker_sha256']:
        raise ValueError('trajectory execution source changed')
    record = {'kind': 'original_complete_trajectory_isolated_v1', 'status': 'completed',
              'database_sha256': args.database_sha256, 'contract_sha256': args.contract_sha256,
              'source_manifest_sha256': args.source_manifest_sha256,
              'worker_sha256': sha(__file__), 'transport_open_count': opens,
              'oracle_result': result, 'original_trajectory_invocations': 1,
              'numerical_tolerances': [1e-8, 1e-8]}
    with args.output.open('x') as dst:
        json.dump(record, dst, indent=2, allow_nan=False)
        dst.write('\n')


if __name__ == '__main__':
    main()
