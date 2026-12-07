"""Read original stage-one per-sequence values; no metric/model rerun or CI."""
from pathlib import Path
import datetime
import hashlib
import json
import math

P = Path(__file__).resolve().parent
DOCS = P.parent
MANIFEST = DOCS / 'K-stage1-all-config-tracking-figure-20261029/figure-source-manifest.json'
TABLE = DOCS / 'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'


def pin(path):
    raw = path.read_bytes()
    return {'path': str(path.resolve()), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def discrepancy(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        return max((discrepancy(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((discrepancy(x, y) for x, y in zip(a, b)), default=0.)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        assert math.isfinite(a) and math.isfinite(b)
        assert abs(a-b) <= 1e-8 + 1e-8 * abs(b)
        return abs(a-b)
    assert a == b
    return 0.


def main():
    manifest = json.loads(MANIFEST.read_bytes())
    assert pin(TABLE)['sha256'] == manifest['source_table']['sha256']
    table = json.loads(TABLE.read_bytes())
    originals = manifest['source_files_full_sha_read_back']
    for record in originals:
        assert pin(Path(record['path'])) == record
    assert len(originals) == 65
    rows, checks = [], []
    common_sequences = None
    for config in table['rows']:
        run = config['run_id']
        candidates = [Path(r['path']) for r in originals if run in Path(r['path']).parts]
        assert len(candidates) == 5
        def load(name):
            selected = [p for p in candidates if p.name == name]
            assert len(selected) == 1
            return json.loads(selected[0].read_bytes()), pin(selected[0])
        metrics, metric_pin = load('metrics.json')
        report, report_pin = load('report.json')
        engine, engine_pin = load('actual-engine-receipt.json')
        assert report_pin['sha256'] == config['original_report_sha256']
        assert engine_pin['sha256'] == config['independent_engine_receipt_sha256']
        assert report['files']['metrics.json']['sha256'] == metric_pin['sha256']
        assert engine['input_evidence']['metrics_sha256'] == metric_pin['sha256']
        assert engine['input_evidence']['predictions_sha256'] == report['predictions_sha256'] == config['original_prediction_stream_sha256']
        assert engine['strict_replay_pass'] == config['strict_replay_pass']
        assert engine['all_original_full_sequence_and_cohort_metrics_independently_reproduced']
        seqs = metrics['trackeval']['car']['sequences']
        assert len(seqs) == 21 and sum(v['frames'] for v in seqs.values()) == 3316
        assert set(seqs) == set(report['coverage']['final_sequence_commit_sha256'])
        if common_sequences is None:
            common_sequences = sorted(seqs)
        assert sorted(seqs) == common_sequences
        delta = discrepancy(seqs, engine['actual_metrics']['trackeval']['car']['sequences'])
        for seq, values in sorted(seqs.items()):
            scalars = {k: math.fsum(values['HOTA'][k])/len(values['HOTA'][k]) for k in ('HOTA', 'AssA', 'DetA')}
            scalars['IDF1'] = values['Identity']['IDF1']
            rows.append({'run_id': run, 'method': config['method'], 'seed': config['seed'],
                         'sequence': seq, 'frames': values['frames'], 'gt_objects': values['gt_objects'],
                         'per_sequence_raw_fraction': scalars,
                         'strict_replay_pass': config['strict_replay_pass'],
                         'historical_descriptive_only': config['historical_descriptive_only'],
                         'original_metrics_sha256': metric_pin['sha256'],
                         'original_prediction_sha256': report['predictions_sha256'],
                         'original_sequence_commit_sha256': report['coverage']['final_sequence_commit_sha256'][seq]})
        checks.append({'run_id': run, 'sequences': 21, 'frames': 3316,
                       'sequence_values_independent_engine_max_abs': delta,
                       'strict_replay_pass': config['strict_replay_pass'],
                       'source_metric': metric_pin, 'source_report': report_pin, 'independent_engine': engine_pin})
    assert len(rows) == 273 and len({(r['run_id'], r['sequence']) for r in rows}) == 273
    out = {'kind': 'stage1_original_per_sequence_statistical_input_audit_v1',
           'at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
           'entry': pin(Path(__file__)), 'source_manifest': pin(MANIFEST), 'source_table': pin(TABLE),
           'source_files_full_sha_read_back': originals, 'config_checks': checks,
           'dataset_scope': table['dataset_scope'], 'common_sequence_ids': common_sequences,
           'rows': rows, 'sequence_metric_rows': 273,
           'cohort_official_combine_sequences_preserved': True,
           'per_sequence_values_do_not_replace_official_cohort_metric': True,
           'bootstrap_executed': False, 'metrics_or_models_rerun': False,
           'statistical_sampling_contract': {'unit': 'sequence cluster retaining all three seeds', 'seed': 1337, 'replicates': 10000},
           'remaining_gaps': ['Resolve and explicitly label the bootstrap estimand versus official nonlinear cohort combine before inference.',
                              'Per-sequence nuScenes AMOTA and FP/FN/IDS/Frag are not supplied by these metric files; do not manufacture them from cohort totals.',
                              'M3 historical failed seed remains visible and cannot enter qualified three-seed inference.',
                              'This seen SPD val stage-one cohort does not qualify the final A-K method or confirmatory paper claims.'],
           'full_K_accepted': False, 'full_A_K_complete': False}
    dest = P / ('stage1-sequence-statistics-input-audit-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S') + '.json')
    with dest.open('x') as stream:
        json.dump(out, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': pin(dest), 'rows': len(rows), 'configs': len(checks), 'bootstrap_executed': False}))


if __name__ == '__main__':
    main()
