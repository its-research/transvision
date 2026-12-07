"""One authorized fixed-output, single-frame joint-GT geometry diagnostic."""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import time
import traceback
import zipfile
import hashlib
from geometry_common import ref, read, frozen_functions, analyze, compare_legacy, validate_authority

P = Path(__file__).resolve().parent
PYTHON = '/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--authorization-sha256', required=True)
    args = parser.parse_args()
    authority_pin = ref(args.authorization)
    assert authority_pin['sha256'] == args.authorization_sha256
    contract_pin = ref(P/'execution-contract.json')
    authority = read(authority_pin)
    validate_authority(authority, contract_pin['sha256'], ref(__file__)['sha256'])
    out = P/'GT-geometry-once'
    out.mkdir(exist_ok=False)
    wall, cpu = time.monotonic(), time.process_time()
    save(out/'actual-start.json', dict(at=datetime.datetime.now().astimezone().isoformat(), PID=os.getpid(), contract=contract_pin, authorization=authority_pin, entry=ref(__file__)))
    try:
        assert str(Path(sys.executable).absolute()) == PYTHON
        contract = read(contract_pin)
        for pin in contract['code'].values():
            assert ref(pin['path']) == pin
        inputs = read(contract['inputs'])
        for pin in inputs['assets'].values():
            assert ref(pin['path']) == pin
        selected = read(inputs['assets']['qualified_selected_pair'])
        assert selected['baseline_original_all7_outputs_within1e8'] and not selected['new_model_GT_or_search']
        baseline = read(inputs['assets']['baseline_outputs'])
        control = read(inputs['assets']['control_outputs'])
        for output in (baseline, control):
            assert (output['sequence'], output['seed'], output['event']) == ('0080',1337,10)
            assert output['box_reference_timestamp_us'] == inputs['reference_timestamp_us']
            assert output['decision_timestamp_us'] == inputs['decision_timestamp_us']
            assert len(output['predictions']) == 24
        assert {r['track_id'] for r in baseline['predictions']} == {r['track_id'] for r in control['predictions']}
        reference = inputs['reference_timestamp_us']
        transform, solve = frozen_functions(P/'frozen')
        members, member_pins = {}, {}
        with zipfile.ZipFile(inputs['assets']['joint_archive']['path']) as archive:
            for key, declaration in inputs['GT_and_pose_members'].items():
                raw = archive.read(declaration['member'])
                assert len(raw) == declaration['bytes']
                assert hashlib.sha256(raw).hexdigest() == declaration['sha256']
                members[key] = json.loads(raw)
                member_pins[key] = declaration
        old = read(inputs['assets']['legacy_event10'])
        a = analyze(baseline['predictions'], members['GT'], members['lidar'], members['world'], reference, transform, solve)
        compare_legacy(a, old)
        assert (a['ROI_prediction_count'],a['ROI_GT_count']) == (8,3)
        save(out/'legacy-baseline-parity.json', dict(passed=True, semantic_ATOL_RTOL=[1e-8,1e-8], exact_original_prediction_commit=old['prediction_commit'], original_source_members=member_pins, independent_transform_and_assignment_checks_passed=True))
        save(out/'baseline-GT-diagnostic.json', a)
        b = analyze(control['predictions'], members['GT'], members['lidar'], members['world'], reference, transform, solve)
        save(out/'control-GT-diagnostic.json', b)
        changed = selected['comparison']['changed_common_above_original_tolerance']
        tracked = {}
        for row in changed:
            tid = row['track_id']
            tracked[tid] = dict(baseline=next(r for r in a['all_original_track_ROI_status'] if r['track_id']==tid), control=next(r for r in b['all_original_track_ROI_status'] if r['track_id']==tid))
        pairs = lambda result: {(r['prediction_id'],r['GT_id']) for r in result['matches']}
        result = dict(at=datetime.datetime.now().astimezone().isoformat(), contract=contract_pin, authorization=authority_pin,
                      baseline_legacy_parity_passed_before_control=True,
                      original_source_members=member_pins,
                      baseline_summary={k:a[k] for k in ('ROI_prediction_count','ROI_GT_count','distance_sum_m','unmatched_predictions','unmatched_GT')},
                      control_summary={k:b[k] for k in ('ROI_prediction_count','ROI_GT_count','distance_sum_m','unmatched_predictions','unmatched_GT')},
                      baseline_match_count=len(a['matches']),control_match_count=len(b['matches']),same_match_identity_pairs=pairs(a)==pairs(b),
                      changed_output_tracks_ROI=tracked,
                      legacy_raw_Car_Truck_Van_Bus50m_and_XY2m_diagnostic_only=True,
                      official_native_metrics_or_velocity_truth_or_identity_recovery_gain_proven=False,
                      formal_full_F_H_I_K_A_K_accepted=False,
                      new_search_state_model_or_full_sequence_execution=False,
                      wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu)
        save(out/'result.json', result)
        for pin in inputs['assets'].values():
            assert ref(pin['path']) == pin
        for pin in contract['code'].values():
            assert ref(pin['path']) == pin
        save(out/'actual-exit.json', dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=0,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False))
        print(json.dumps(dict(output=str(out/'result.json'),exit_code=0)))
    except BaseException as error:
        save(out/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),automatic_retry=False))
        save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=1,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
