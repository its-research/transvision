"""Independently read back the completed 0078 trajectory comparison.

This validates the runner's original/candidate digest files and provenance;
it does not execute all six teacher checks or admit a model or experiment.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os

HERE = Path(__file__).resolve().parent
RUNNER = HERE / 'compare_full0078_trajectory.py'
EXPECTED_RUNNER = 'befeebac992f755acabc336d7e895f2fa60340bd958b21f26d72a6f84c60ed6f'
EXPECTED_DB = '2c86c4d71c0ac8f57524fc4b5bd10f9dfc74be5032aa7787ed2e6512a7ea09d2'
EXPECTED_RAW = '9af6d189567bbb2f4abd3554d1409d36a0cbcb59d9095faf7f3cda90b135347b'
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DBDIR = BASE / 'teacher1337-original0078-source-bound-lossless-storage-20261028T0752'
DB = DBDIR / 'sequence0078.compact.sqlite'
STORAGE = DBDIR / 'independent-storage-readback.json'
REF = BASE / 'teacher1337-original-raw-two-sequence-readback-20261028T0150/sequence0078/output/verification/sequence-numeric-result.json'
SOURCES = {STORAGE: '94bc076e7d62d95f3e5a0f219f2970adfd9065755581ea08dafcbf64e6f1f602',
           REF: '60609b80e8ef1d495d925540bd0fd4529f6d725c2635c3a62591da1964f50386',
           HERE / 'snapshot_cache.py': 'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e',
           HERE.parent / 'candidate_reader.py': '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd',
           BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py': '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9',
           BASE / 'local-workspace/transvision/tools/event_track_v2x/compact_teacher_oracle_adapter.py': '8fe811b32ba8a1e41813184a90f5eebb58335f06799affc7b485fb65ed24cdcb'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def normal(result):
    return {k: v for k, v in result.items() if k != 'elapsed_seconds'}


def source_normal(result):
    return {k: v for k, v in result.items() if k not in ('database_sha256', 'elapsed_seconds', 'max_abs_error')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--exit-observation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    assert all(p.is_absolute() for p in (args.run_dir, args.exit_observation, args.output))
    assert not any(p.is_symlink() for p in (args.run_dir, *args.run_dir.parents))
    assert sha(RUNNER) == EXPECTED_RUNNER
    assert sha(DB) == EXPECTED_DB
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    storage, reference = (json.loads(p.read_bytes()) for p in (STORAGE, REF))
    assert storage['source_sha256'] == EXPECTED_RAW and storage['compact_sha256'] == EXPECTED_DB
    assert storage['all_original_witness_bytes_independently_equal']
    assert storage['all_original_nonwitness_typed_tables_independently_equal']
    assert reference['original_database_sha256'] == EXPECTED_RAW and reference['unchanged_six_oracles_complete']
    launch_path = args.run_dir / 'launch-receipt.json'
    launch = json.loads(launch_path.read_bytes())
    assert launch['entry_sha256'] == EXPECTED_RUNNER and launch['root'] == str(args.run_dir)
    terminal = json.loads(args.exit_observation.read_bytes())
    assert terminal['session_id'] == launch['unified_exec_session'] and terminal['exit_code'] == 0
    assert terminal.get('source') == 'unified_exec_session_final_completion'
    assert not (args.run_dir / 'failure.json').exists()
    report_path = args.run_dir / 'full-trajectory-comparison.json'
    report = json.loads(report_path.read_bytes())
    assert report['entry_sha256'] == EXPECTED_RUNNER
    assert report['input_database_sha256'] == EXPECTED_DB and report['original_database_sha256'] == EXPECTED_RAW
    assert report['events'] == 40 and report['labels'] == 26352
    assert report['per_label_frozen_return_digests_all_equal']
    baseline_path, candidate_path = (args.run_dir / (x + '-result.json') for x in ('baseline', 'candidate'))
    baseline, candidate = (json.loads(p.read_bytes()) for p in (baseline_path, candidate_path))
    assert report['baseline'] == baseline and report['candidate'] == candidate
    assert baseline['mode'] == 'baseline' and candidate['mode'] == 'candidate'
    assert normal(baseline['frozen_result']) == normal(candidate['frozen_result'])
    assert source_normal(baseline['frozen_result']) == source_normal(reference['numeric']['targets'])
    assert baseline['frozen_result']['labels'] == candidate['frozen_result']['labels'] == 26352
    assert baseline['frozen_result']['events'] == candidate['frozen_result']['events'] == 40
    assert baseline['frozen_result']['atol'] == baseline['frozen_result']['rtol'] == 1e-8
    assert candidate['frozen_result']['atol'] == candidate['frozen_result']['rtol'] == 1e-8
    for row in (baseline, candidate):
        assert math.isfinite(row['wall_seconds']) and row['wall_seconds'] > 0
        assert math.isfinite(row['cpu_seconds']) and row['cpu_seconds'] > 0
    paths = [args.run_dir / (x + '-per-label-digests.bin') for x in ('baseline', 'candidate')]
    assert all(p.stat().st_size == 26352 * 32 for p in paths)
    count = 0
    with paths[0].open('rb') as a, paths[1].open('rb') as b:
        while True:
            left, right = a.read(32), b.read(32)
            assert left == right
            if not left:
                break
            assert len(left) == 32
            count += 1
    assert count == 26352
    assert sha(paths[0]) == baseline['labels_digest_sha256']
    assert sha(paths[1]) == candidate['labels_digest_sha256']
    assert sha(paths[0]) == sha(paths[1])
    assert not report['full_six_oracle_acceptance'] and not report['candidate_installed_in_production']
    result = {'at': datetime.datetime.now().astimezone().isoformat(),
              'kind': 'independent_readback_of_complete_one_oracle_comparison',
              'run_dir': str(args.run_dir), 'report_sha256': sha(report_path),
              'baseline_report_sha256': sha(baseline_path), 'candidate_report_sha256': sha(candidate_path),
              'per_label_digest_bytes_compared': paths[0].stat().st_size,
              'per_label_digest_sha256': sha(paths[0]), 'events': 40, 'labels': count,
              'frozen_trajectory_summaries_equal_excluding_elapsed': True,
              'original_raw_accepted_trajectory_summary_source_joined': True,
              'same_process_baseline_wall_seconds': baseline['wall_seconds'],
              'same_process_candidate_wall_seconds': candidate['wall_seconds'],
              'same_process_baseline_cpu_seconds': baseline['cpu_seconds'],
              'same_process_candidate_cpu_seconds': candidate['cpu_seconds'],
              'candidate_cache_stats': candidate['cache'],
              'session_exit_observation_sha256': sha(args.exit_observation),
              'scope': 'Single trajectory oracle, same Mac process, baseline then candidate. OS cache/order and concurrent work may bias timing.',
              'full_teacher_or_six_oracle_acceptance': False, 'full_A_K_acceptance': False,
              'candidate_installed_in_existing_tasks': False}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({'readback': str(args.output), 'sha256': sha(args.output),
                      'events': result['events'], 'labels': count}, ensure_ascii=False))


if __name__ == '__main__':
    main()
