"""Read back existing fixed synthetic evidence; do not execute scientific engines.

This audit joins historical reports to original bytes and event identifiers. It
does not rerun posterior, tracker, continuous-state or action computations.
"""
import datetime
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'stage2-physical-event-inputs-20261011'
RUN = SOURCE / 'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'


def main():
    checked = {}

    def read(path, expected=None, size=None):
        path = Path(path)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None:
            assert digest == expected, (path, digest, expected)
        if size is not None:
            assert len(data) == size, (path, len(data), size)
        checked[str(path)] = {'sha256': digest, 'bytes': len(data)}
        return data

    def load(path, expected=None):
        return json.loads(read(path, expected))

    read(Path(__file__).resolve())
    qualification = load(SOURCE / 'complete-replay-qualification-current.json')
    reports = {}
    for name, evidence in qualification['evidence'].items():
        assert Path(evidence['path']).resolve() == (RUN / name).resolve()
        reports[name] = load(evidence['path'], evidence['sha256'])
    manifest = reports['independent-byte-readback.json']['metadata']['manifest']['files']
    assert len(manifest) == 94
    for name, evidence in manifest.items():
        target = (RUN / name).resolve()
        assert target.is_relative_to(RUN.resolve())
        read(target, evidence['sha256'], evidence['bytes'])

    # Match actual auditor bytes rather than merely trusting report booleans.
    pinned_sources = {}
    available_sources = {}
    for path in SOURCE.glob('*.py'):
        available_sources.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), []).append(path)
    for name, report in reports.items():
        if 'auditor_sha256' in report:
            digest = report['auditor_sha256']
            assert digest in available_sources, (name, digest)
            path = available_sources[digest][0]
            read(path, digest)
            pinned_sources[name] = str(path)

    factor = reports['independent-full-event-byte-factor-admission.json']
    continuous = reports['independent-continuous-linux-state-admission.json']
    dp = reports['independent-full-partition-dp-admission.json']
    decimal = reports['independent-full-partition-decimal-admission.json']
    marginal = reports['independent-all-events-global-root-marginal-admission.json']
    regret = reports['independent-all-events-global-regret-bound-admission.json']
    assert regret['marginal_evidence_sha256'] == checked[str(RUN / 'independent-all-events-global-root-marginal-admission.json')]['sha256']
    cases = ['physical_path_crossing', 'geometric_occlusion_reappearance']
    for report in [factor, continuous, dp, decimal, marginal]:
        rows = report.get('reports', report.get('rows'))
        assert len(rows) == 2 and {x['case'] for x in rows} == set(cases)
    outcomes = []
    expected_coverage = set()
    for case in cases:
        inputs = load(RUN / case / 'input.json')
        factors = load(RUN / case / 'factors.json')
        assert factors['input_sha256'] == checked[str(RUN / case / 'input.json')]['sha256']
        assert factors['online_neural_checkpoint_applied'] is False
        schedule = inputs['schedule']
        events = [str(x['event_id']) for x in schedule]
        assert len(events) == len(set(events)) == 21
        expected_coverage.update((case, e) for e in events)
        for source, key in [(dp, 'events'), (decimal, 'events'), (marginal, 'all_event_reports')]:
            row = next(x for x in source['reports'] if x['case'] == case)
            assert [str(e['event_id']) for e in row[key]] == events
            for event, registered in zip(row[key], schedule):
                assert event['observations'] == registered['available_observations']
        rows = [x for x in regret['rows'] if x['case'] == case]
        assert len(rows) == 21 and {str(x['event_id']) for x in rows} == set(events)
        for row in rows:
            audit = load(RUN / case / (row['event_id'] + '-audit.json'))
            assert len(audit['components']) == 1
            assert row['reported_risk_bound'] == audit['components'][0]['decision']['risk_bound']
            prediction = load(RUN / case / (row['event_id'] + '-prediction.json'))
            # The audit points to the canonical commit, not the pretty JSON file hash.
            payload = {k: v for k, v in prediction.items() if k != 'commit_sha256'}
            canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            assert prediction['commit_sha256'] == hashlib.sha256(canonical).hexdigest()
            assert audit['prediction_sha256'] == prediction['commit_sha256']
            # Join stored values only; do not recompute a posterior or change tolerance.
            matched = next(x for x in next(r for r in marginal['reports'] if r['case'] == case)['all_event_reports'] if x['event_id'] == row['event_id'])
            assert row['global_regret'] == matched['global_all_legal_model_regret']
            assert matched['rowwise_optimum_has_legal_history'] and matched['no_future_factor_used']
        factor_row = next(x for x in factor['rows'] if x['case'] == case)
        assert factor_row['all_events_verified'] == 21 and factor_row['recovery_event_records'] == 0
        numeric_row = next(x for x in continuous['reports'] if x['case'] == case)
        assert numeric_row['all_events'] == 21
        outcomes.append({
            'case': case, 'events': 21, 'observations': len(inputs['observations']),
            'prediction_rows': numeric_row['prediction_rows'],
            'recorded_model_regret_max': max(x['global_regret'] for x in rows),
            'recorded_bound_equal_one_events': sum(x['reported_risk_bound'] == 1.0 for x in rows),
            'recorded_bound_below_one_events': sum(x['reported_risk_bound'] < 1.0 for x in rows),
            'output_recovery_records': 0,
        })
    assert len(regret['rows']) == 42
    assert {(x['case'], str(x['event_id'])) for x in regret['rows']} == expected_coverage
    assert continuous['atol'] == continuous['rtol'] == 1e-4
    assert continuous['branch_hash_checks'] == 208
    assert continuous['independent_stored_root_state_checks'] == 2113
    for report in [dp, decimal, marginal]:
        assert report['candidate_truncation'] is False
    assert qualification['recovery_advantage_proven'] is False
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    result = {
        'checked_at': now.isoformat(), 'mode': 'existing_byte_source_coverage_and_recorded_value_join',
        'run_id': qualification['run_id'], 'original_members_read_back': len(manifest),
        'report_references_read_back': len(reports), 'auditor_source_bindings': pinned_sources,
        'files': checked, 'outcomes': outcomes,
        'full_event_coverage': 42, 'stored_branch_hash_checks': 208,
        'stored_root_state_checks': 2113, 'continuous_original_atol_rtol': [1e-4, 1e-4],
        'all_file_and_event_joins_passed': True,
        'numerical_engines_rerun': False, 'original_transport_archive_read_back_this_run': False,
        'new_scientific_acceptance': False, 'full_F_acceptance': False,
        'limitations': [
            'Two fixed synthetic factor streams only; neither learned models nor real-data recovery.',
            'Float64 and Decimal80 historical sums are not rigorous interval certificates.',
            'Model root-Hamming risk and regret do not measure physical truth identity risk.',
            'Both complete streams recorded zero recovery events; no recovery advantage is established.',
            'Bound equal to one is the trivial normalized-loss ceiling; validity alone does not establish informative tightness.',
            'Historical Linux numerical recomputation is source-bound and byte-preserved, not repeated by this reader.',
        ],
    }
    destination = BASE / ('stage2-physical-evidence-revalidation-' + now.strftime('%Y%m%dT%H%M%S') + '.json')
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'path': str(destination), 'files': len(checked), 'outcomes': outcomes}, ensure_ascii=False))


if __name__ == '__main__':
    main()
