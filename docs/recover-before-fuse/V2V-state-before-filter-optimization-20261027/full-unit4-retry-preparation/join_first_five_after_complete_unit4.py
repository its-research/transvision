"""Read back five complete cases only after the authorized pipeline exits0.

No oracle, model, tracker, or failed attempt is rerun. Partial coverage is not full81.
"""
from pathlib import Path
import argparse, datetime, hashlib, importlib.util, json, sys

P = Path(__file__).resolve().parent
Q = P.parents[1] / 'V2V-fresh-state-query-cache-candidate-20261027'
B = Path('/Volumes/Data/test/recover-before-fuse')
PIPELINE = B / 'V2V-unit4-authorized-complete-pipeline-runtime-route-20261027T1843'
OLD_PROOF = Q / 'first-four-original-exit-recovered-coverage-readback.json'
OLD_SHA = 'e321e1d94bb4d66b2c9536fd85d3695bac3be62cf44da292391e7b96d93b0a4d'
HELPER_SHA = 'ef039168218afbaaaf6a673d680e5603b88fb84f1f43220830f3af9c43d3efb5'
TASK = 'b71c2e8c7e6b49019936768ac07d452d'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def read_pinned(record):
    path = Path(record['path'])
    assert path.is_absolute() and sha(path) == record['sha256']
    return json.loads(path.read_bytes())

def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def original_four():
    assert sha(OLD_PROOF) == OLD_SHA
    proof = json.loads(OLD_PROOF.read_bytes())
    assert proof['observed_original_collector_exit_code'] == 0
    assert proof['exact_complete_full81_per_case_assertions_for_all_four'] is True
    assert proof['original_exit_code_inferred'] is False
    assert proof['counts'] == dict(cases=4, events=603, rows=58235, potential_entries=496806)
    exit_proof = read_pinned(proof['original_exit_direct_evidence'])
    assert exit_proof['directly_recorded_exit_code'] == 0
    assert exit_proof['exit_code_inferred_from_logs_or_process_absence'] is False
    terminal = read_pinned(proof['original_collector_terminal_receipt'])
    assert terminal['observed_coordinator_exit_code'] == 0 and terminal['all_six_reports_full_SHA_readback']
    assert terminal['six_checks_completed'] and terminal['exact_full81_per_case_assertions_passed']
    assert proof['index']['sha256'] == '6f9b52b7825beb3eb0ae7f40268c94cdc8981c165a73fc36a18c4f8dd42f1ace'
    index = read_pinned(proof['index'])
    assert len(index['cases']) == 4
    assert sha(Q / 'verify_partial_report_index.py') == HELPER_SHA
    return proof, index['cases']

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--observed-pipeline-exit-code', type=int,
                    help='Actual exit code returned by the runtime-routed pipeline tool session; never inferred.')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    assert not sys.flags.optimize
    old, cases = original_four()
    if a.preflight_only:
        print(json.dumps({'original_four_terminal_provenance_bound': True,
                          'current_accepted_cases': 4, 'new_unit_accepted': False,
                          'numeric_or_join_execution': False, 'full81_accepted': False}))
        return
    assert a.observed_pipeline_exit_code == 0, 'direct observed pipeline exit0 required'
    assert a.output and a.output.is_absolute() and a.output.is_relative_to(B)
    assert not any(x.is_symlink() for x in [a.output, *a.output.parents]) and not a.output.exists()
    assert sha(P / 'run_complete_unit4_six_checks.py') == 'bf8e37c946f636b4d4cfa7903f340c0ef1338a9ea0ccbb0745ff099314010783'
    assert sha(P / 'collect_unit4_six_checks.py') == 'db398ee7490f6b0649c5931066072e330759e971f5420e1d0d6db37f56b4ae79'
    complete = json.loads((PIPELINE / 'authorized-unit4-complete.json').read_bytes())
    terminal = json.loads((PIPELINE / 'pipeline-terminal.json').read_bytes())
    assert terminal['failure'] is None and not (PIPELINE / 'pipeline-failure.json').exists()
    assert complete['task_id'] == TASK and complete['full81_accepted'] is False
    final = PIPELINE / 'collection/independent-output-prefilter/unit4-six-checks-terminal-full-readback.json'
    assert Path(complete['final_receipt']) == final and sha(final) == complete['sha256']
    result = json.loads(final.read_bytes())
    assert result['unit_index'] == 4 and (result['events'], result['factor_rows']) == (180, 23040)
    assert result['observed_supervisor_exit_code'] == 0
    assert result['complete_unit4_six_independent_checks_passed'] and result['exact_full81_per_case_assertions_passed']
    assert result['original84_prediction_prefix_byte_exact'] and result['source_chain_not_rewritten']
    assert result['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and result['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert result['actual_production_runtime_manifest_sha256'] == 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
    for name in ('six-independent-checks', 'terminal-full-SHA-readback'):
        observed = json.loads((PIPELINE / (name + '-observed-exit.json')).read_bytes())
        assert observed['observed_exit_code'] == 0
    for row in result['complete_SHA_readback']:
        assert Path(row['path']).stat().st_size == row['bytes'] and sha(row['path']) == row['sha256']
    cases = cases + [result['complete_case_for_future_full81_join']]
    assert len({(r['seed'], r['sequence_id'], r['delay_us']) for r in cases}) == 5
    a.output.mkdir()
    index = a.output / 'five-complete-case-index.json'
    save(index, {'cases': cases, 'scope': 'five complete cases only; no full81 or metrics claim'})
    helper = Q / 'verify_partial_report_index.py'
    spec = importlib.util.spec_from_file_location('unchanged_five_case_readback_join', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    joined = module.verify(index, sha(index))
    assert joined['counts']['cases'] == 5 and joined['counts']['events'] == 783 and joined['counts']['rows'] == 81275
    assert joined['full81_accepted'] is False
    save(a.output / 'five-complete-cases-terminal-readback.json', {
        'at': datetime.datetime.now().astimezone().isoformat(), 'counts': joined['counts'],
        'index': {'path': str(index), 'sha256': sha(index)}, 'strict_case_join': joined,
        'original_four_proof': {'path': str(OLD_PROOF), 'sha256': OLD_SHA},
        'new_unit_final_receipt': {'path': str(final), 'sha256': sha(final)},
        'observed_pipeline_exit_code': a.observed_pipeline_exit_code,
        'new_numeric_rerun_started': False, 'full81_accepted': False,
        'independent_metrics_complete': False, 'full_A_K_complete': False,
        'teacher_modified': False, 'source_data_deleted': False})
    print(json.dumps({'strict_complete_partial_counts': joined['counts'], 'full81_accepted': False}))

if __name__ == '__main__':
    main()
