"""Independent frozen teacher targets and trajectory for the paired admission prefix.

Runs only on an admitted Linux CPU process with CUDA hidden. This is not a
replacement for complete 46-sequence teacher collection and independent audit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
SEQUENCE = '0000'
EVENTS = 8
PLAN_SHA = '235397f9a2fb3c3cf8f8cd068bc21f65f22d9cd36255a27f96234a379b7c4644'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_report_scope(report):
    assert report['prefix_parity_passed'] is True
    assert report['events'] == EVENTS
    assert report['input_plan']['expected_events'] == EVENTS
    assert report['input_plan']['expected_sequences'] == [SEQUENCE]
    for field in ('predictions_exact', 'audit_targets_actions_factors_exact',
                  'witnesses_fully_decoded_bytes_and_SHA_equal', 'audit_chain_validated_separately'):
        assert report[field] is True
    assert report['teacher_target_rows_compared'] > 0
    assert report['full_teacher_acceptance'] is False


def check_result(result, *, database_sha):
    assert result['database_sha256'] == database_sha
    assert result['sequence_id'] == SEQUENCE and result['events'] == EVENTS
    assert result['scientific_acceptance'] is False
    for kind in ('numeric', 'trajectory'):
        r = result[kind]
        assert r['events'] == EVENTS and r['database_sha256'] == database_sha
        assert r['atol'] == r['rtol'] == 1e-8
        assert r['labels'] > 0
        assert r['all_18_features_and_signed_targets_independently_recomputed'] is True
    assert result['numeric']['labels'] == result['trajectory']['labels']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--events-asset', type=Path, required=True)
    p.add_argument('--frozen-plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('OMP_NUM_THREADS') == os.environ.get('OPENBLAS_NUM_THREADS') == '1'
    assert args.original.resolve() != args.candidate.resolve() and not args.output.exists()
    pins = json.loads((HERE / 'prefix-oracle-source-pins.json').read_text())
    for name, digest in pins.items():
        assert sha(HERE / name) == digest, name
    assert sha(args.frozen_plan) == PLAN_SHA
    plan = json.loads(args.frozen_plan.read_text())
    assert sha(args.events_asset) == plan['events']['sha256']
    asset = json.loads(args.events_asset.read_text())
    assert len(asset['events']) == 7445 and len(asset['origin_us_by_sequence']) == 46
    events = [e for e in asset['events'] if e['sequence_id'] == SEQUENCE][:EVENTS]
    assert len(events) == EVENTS
    comparison_sha = sha(args.comparison)
    comparison = json.loads(args.comparison.read_text())
    verify_report_scope(comparison)
    assert comparison['input_plan']['configuration'] == plan['configuration']
    sys.path.insert(0, str(HERE / 'prefix-oracle'))
    import verify_portable_sequence_targets_candidate as verifier
    from importlib.util import spec_from_file_location, module_from_spec
    comparison_root = HERE.parent
    spec = spec_from_file_location('paired_comparison_reader', comparison_root / 'compare_event_outputs.py')
    reader = module_from_spec(spec); spec.loader.exec_module(reader)
    binding = json.loads((comparison_root / 'full-runtime-source-binding.json').read_text())
    results = {}
    for variant, root in (('original', args.original), ('candidate', args.candidate)):
        side_plan, receipt, measurement, db = reader.read_side(root, variant, binding)
        semantic_plan = dict(side_plan); del semantic_plan['source_sha256']
        assert semantic_plan == comparison['input_plan']
        assert measurement == comparison['measurements'][0 if variant == 'original' else 1]
        row = dict(bytes=db.stat().st_size, sha256=sha(db))
        started, cpu = time.perf_counter(), time.process_time()
        result = verifier.verify_targets(db, row, sequence=SEQUENCE,
                                         configuration=plan['configuration'], events=events,
                                         progress=lambda v: print(json.dumps(dict(variant=variant, progress=v)), flush=True))
        check_result(result, database_sha=row['sha256'])
        assert result['numeric']['labels'] == comparison['teacher_target_rows_compared']
        results[variant] = dict(result=result, wall_seconds=time.perf_counter()-started,
                                CPU_seconds=time.process_time()-cpu)
    assert results['original']['result']['numeric']['labels'] == results['candidate']['result']['numeric']['labels']
    for name, digest in pins.items():
        assert sha(HERE / name) == digest, name
    assert sha(args.comparison) == comparison_sha
    report = dict(scope='paired 0000 first8 real teacher events only', sequence=SEQUENCE, events=EVENTS,
                  source_pins=pins, original_plan_sha256=PLAN_SHA, comparison_sha256=comparison_sha,
                  independent_target_recomputation_passed=True, independent_trajectory_passed=True,
                  atol=1e-8, rtol=1e-8, results=results, full46_teacher_accepted=False,
                  priority_training_admitted=False, full_A_K_accepted=False)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(stage='optimized_teacher_prefix_independent_targets_passed', events=EVENTS,
                         labels=results['candidate']['result']['numeric']['labels'], full46_teacher_accepted=False)), flush=True)


if __name__ == '__main__':
    main()
