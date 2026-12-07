"""Verify a complete SSH112 terminal readback; metadata only, no oracle replay."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def verify(path):
    raw = Path(path).read_bytes()
    readback = json.loads(raw)
    state = readback['state']
    assert state['Status'] == 'exited' and state['Running'] is False
    assert state['ExitCode'] == 0 and state['OOMKilled'] is False and state['Pid'] == 0
    files = {}
    for name, spec in readback['files'].items():
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        data = base64.b64decode(spec['base64'], validate=True)
        assert len(data) == spec['bytes'] and digest(data) == spec['sha256']
        files[name] = data
    policy = json.loads(files['supervision/policy.json'])
    input_gate = json.loads(files['supervision/input-admission.json'])
    assert policy['container_id'] == input_gate['container_id'] == readback['container_id']
    assert policy['container_name'] == 'rbf-forest2027-full-semantics-20261022'
    assert input_gate['guard_ready_before_request'] is True
    terminal = json.loads(files['output/terminal.json'])
    assert terminal['status'] == 'completed'
    assert terminal['result_sha256'] == digest(files['output/result.json'])
    result = json.loads(files['output/result.json'])
    assert result['status'] == 'completed' and result['CacheAdmission_passed'] is True
    assert result['original_local_gate_assertions_passed'] is True
    assert result['real_database_semantic_audits'] == result['sequences'] == 46
    assert result['events'] == 7445
    submission = json.loads((HERE/'full-semantic-bound-inputs-submission-20261022.json').read_bytes())
    assert submission['returncode'] == 0
    assert result['source_pins'] == submission['source_pins']
    pins = result['source_pins']
    package = HERE/'full-semantic-package-20261022'
    for name, sha in pins.items():
        assert digest((package/name).read_bytes()) == sha
    # Import only the exact deployed metadata aggregators, never scientific oracles.
    sys.path.insert(0, str(package))
    from aggregate_semantic_rank_receipts_candidate import aggregate_semantics
    binding = json.loads((package/'dispatch-binding.json').read_bytes())['jobs'][0]
    assert binding['task_id'] == submission['producer_id']
    plan = binding['plan']
    expected = json.loads((HERE/'actual-eight-rank-cohort-coverage-20261019.json').read_bytes())
    rows = expected['input_proof']['reference_rows_by_sequence']
    counts = result['sequence_events']
    # Counts are also bound independently to the original metadata asset.
    event_file = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json')
    event_raw = event_file.read_bytes()
    assert len(event_raw) == plan['events']['bytes'] and digest(event_raw) == plan['events']['sha256']
    groups = {s: [] for s in json.loads(event_raw)['origin_us_by_sequence']}
    for event in json.loads(event_raw)['events']:
        groups[event['sequence_id']].append(event)
    assert counts == {s: len(v) for s,v in groups.items()}
    with tempfile.TemporaryDirectory(prefix='forest2027-report-readback-') as tmp:
        target = Path(tmp)
        reports = []
        for rank in range(8):
            name = f'rank{rank}-verification.json'
            for suffix in ('', '.released.json'):
                (target/(name+suffix)).write_bytes(files['output/'+name+suffix])
            reports.append(target/name)
        coverage = aggregate_semantics(reports,
            semantic_rank_sha256=pins['verify_semantic_rank_candidate.py'],
            semantic_adapter_sha256=pins['semantic_sequence_adapter_candidate.py'],
            plan=plan, groups=groups, rows_by_sequence=rows,
            registered_artifacts=submission['artifacts'],
            verifier_sha256=pins['verify_original_forest_rank_v2_candidate.py'],
            extractor_sha256=pins['stream_archive.py'])
        # Temporary path names are not part of numerical or identity coverage.
        registered = json.loads(files['output/cohort-coverage.json'])
        assert registered == result['cohort']
        for key in ('sequences','events','reference_rows','plan_sha256','all_sequence_semantic_receipt_coverage_verified'):
            assert coverage[key] == registered[key]
        assert [(v['rank'],v['sha256']) for v in coverage['receipt_bindings']] == [(v['rank'],v['sha256']) for v in registered['receipt_bindings']]
    assert coverage['reference_rows'] == 225177
    return dict(readback_sha256=digest(raw), checked_snapshot_at=readback['at'],
        terminal_container_id=readback['container_id'], complete_database_semantic_reports_verified=True,
        sequences=46, events=7445, factor_rows=225177, independent_oracles_per_sequence=5,
        semantic_ATOL=1e-8, semantic_RTOL=1e-8, factor_ATOL=1e-4, factor_RTOL=1e-4,
        scientific_recomputation_on_Mac=False, full_A_K_accepted=False,
        scope='Main forest seed2027 supplied train database semantics and registered report coverage only; paper metrics and dependent teacher remain separate')

if __name__ == '__main__':
    assert len(sys.argv) == 2, 'Pass a complete terminal readback file'
    print(json.dumps(verify(sys.argv[1]), indent=2))
