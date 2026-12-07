"""Reconcile existing complete stage-one bootstrap bytes; never rerun draws."""
from pathlib import Path
import datetime
import hashlib
import json

import numpy as np

P = Path(__file__).resolve().parent
D = P.parent
BASE = Path('/Volumes/Data/test/recover-before-fuse/artifacts')
TRACK = BASE/'rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/independent-sequence-statistics'
NATIVE = BASE/'rbf-stage1-nuscenes-complete-shared-bootstrap-after-admission-20261006T181425503427Z/actual-full-bootstrap'
INDEX = D/'stage1-statistics-component-evidence-index-current-20261011.json'
TABLE = D/'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'
NEW_INPUT = P/'stage1-sequence-statistics-input-audit-20261030T011327.json'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_bytes())


def main():
    checked = {}
    index = read(INDEX)
    for name, record in index['evidence'].items():
        path = Path(record['path'])
        assert ref(path)['sha256'] == record['sha256']
        checked[str(path.resolve())] = ref(path)
    chain = read(D/'stage1-bootstrap-full-input-byte-chain-current-20261011.json')
    for record in chain['inputs']:
        actual = ref(Path(record['path']))
        assert actual['bytes'] == record['bytes'] and actual['sha256'] == record['sha256']
        checked[actual['path']] = actual
    native, native_plan = read(NATIVE/'bootstrap-receipt.json'), read(NATIVE/'plan.json')
    track, track_plan = read(TRACK/'statistics-receipt.json'), read(TRACK/'frozen-statistics-plan.json')
    bytes_audit = read(D/'stage1-existing-bootstrap-byte-readback-current-20261011.json')
    quantile_audit = read(D/'stage1-bootstrap-interval-independent-recompute-current-20261011.json')
    assert ref(NATIVE/'bootstrap-receipt.json')['sha256'] == chain['original_receipt_sha256'] == bytes_audit['original_receipt_sha256']
    assert ref(NATIVE/'plan.json')['sha256'] == native['plan_sha256']
    assert native_plan['input_sha256'] == native['full_input_sha256']
    for filename, digest in native['full_input_sha256'].items():
        assert ref(Path(filename))['sha256'] == digest
    assert ref(TRACK/'frozen-statistics-plan.json')['sha256'] == track['plan_sha256']
    assert native_plan['seed'] == track_plan['seed'] == 1337
    assert native_plan['draws'] == track_plan['draws'] == 10000
    assert native_plan['sequence_order'] == track_plan['sequence_order'] == read(NEW_INPUT)['common_sequence_ids']
    assert native_plan['bit_generator'] == track_plan['bit_generator'] == 'PCG64'
    assert native_plan['sequence_macro_average_used'] is False
    assert track_plan['shared_draws_across_all_seeds_and_models']
    assert not native_plan['physical_session_independence_claimed']
    draws_path = TRACK/'shared-sequence-draws.npy'
    assert ref(draws_path)['sha256'] == track['shared_draws_sha256'] == native_plan['shared_draws_sha256']
    draws = np.load(draws_path, allow_pickle=False)
    assert draws.shape == (10000,21) and draws.dtype == np.dtype('int64')
    assert np.all((draws >= 0) & (draws < 21))
    values_path = NATIVE/'all13-complete-bootstrap-draw-metrics.npy'
    assert ref(values_path)['sha256'] == native['actual_bootstrap_values_sha256'] == bytes_audit['draw_values_sha256'] == quantile_audit['bound_values_sha256']
    values = np.load(values_path, allow_pickle=False)
    assert values.shape == (13,10000,15) and values.dtype == np.dtype('float64')
    assert int(np.isfinite(values).sum()) == values.size == bytes_audit['finite_scalar_values'] == 1950000
    assert quantile_audit['independent_sorted_linear_quantile_checks'] == 210
    assert quantile_audit['maximum_absolute_difference'] == 0.
    assert quantile_audit['M3_failed_intervals_excluded']
    table = read(TABLE)
    bound_runs = []
    for row in table['rows']:
        run = row['run_id']
        original = track['per_run'][run]
        assert original['report_sha256'] == row['original_report_sha256']
        assert original['predictions_sha256'] == row['original_prediction_stream_sha256']
        assert original['strict_replay_pass'] == row['strict_replay_pass'] == native['per_run'][run]['strict_replay_pass']
        for key in ('HOTA','AssA','DetA','IDF1'):
            assert original['raw']['trackeval'][key] == row['values_original_raw_units'][key]
        # Original native matching / threshold aggregation is not replaced by
        # per-sequence scalar averages or a different threshold convention.
        for key, value in original['raw']['nuscenes'].items():
            assert abs(native['per_run'][run]['full_native_metrics'][key]-value) <= 1e-8 + 1e-8*abs(value)
        bound_runs.append(dict(run_id=run, report_sha256=original['report_sha256'],
            predictions_sha256=original['predictions_sha256'], strict_replay_pass=original['strict_replay_pass']))
    assert len(bound_runs) == 13
    comparisons = {'M1-minus-M0','M2-minus-M0','M4-minus-M0'}
    assert set(track['qualified_strict_replay_paired_comparisons']) == comparisons
    assert set(native['qualified_strict_replay_paired_comparisons']) == comparisons
    assert track['models']['M3']['sequence_bootstrap_95_percent_interval'] is None
    assert native['models']['M3']['qualified_10000_sequence_intervals'] is None
    assert track['models']['M1']['original_run_count'] == native['models']['M1']['original_run_count'] == 1
    intervals = {}
    for name in sorted(comparisons):
        intervals[name] = dict(trackeval=track['qualified_strict_replay_paired_comparisons'][name],
                              nuscenes=native['qualified_strict_replay_paired_comparisons'][name])
    for path in (INDEX,TABLE,NEW_INPUT,TRACK/'statistics-receipt.json',TRACK/'frozen-statistics-plan.json',
                 NATIVE/'bootstrap-receipt.json',NATIVE/'plan.json',draws_path,values_path):
        checked[str(path.resolve())] = ref(path)
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), kind='existing_complete_stage1_statistics_reconciled_v1',
        entry=ref(Path(__file__)), fully_rehashed_files=list(checked.values()),
        same_original_metric_and_prediction_bindings=bound_runs,
        shared_draw_shape=list(draws.shape), stored_nuscenes_draw_shape=list(values.shape),
        finite_stored_nuscenes_scalar_values=values.size,
        original_independent_quantile_checks_revalidated=210,
        original_comparison_intervals=intervals,
        existing_statistics_ready_for_seen_SPD_stage1_scope=True,
        new_bootstrap_or_metric_engine_executed=False, existing_live_jobs_changed=False,
        prior_new_input_file_gap_not_global_missing_evidence=True,
        source_of_aggregation_policy='frozen original statistics plan: count recombination, not sequence scalar mean',
        M3_failed_seed_excluded=True, M1_single_deterministic_run=True,
        remaining=['Qualified complete final-method predictions and both datasets under original protocol.',
                   'M3 seed2027 reproducibility qualification before qualified M3 inference.',
                   'Protocol-matched native V2V metrics, all formal comparisons and resource-cost evidence.'],
        full_K_accepted=False, full_A_K_complete=False)
    dest=P/('existing-stage1-statistics-reconciled-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')
    with dest.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(report=ref(dest), source_bound_runs=13, stored_finite_values=values.size,
                         reused_comparisons=sorted(comparisons), new_bootstrap_executed=False)))


if __name__=='__main__':
    main()
