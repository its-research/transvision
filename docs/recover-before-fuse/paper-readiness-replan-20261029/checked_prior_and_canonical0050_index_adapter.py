"""Original checked_prior plus explicit canonical-source audit dispatch.

No old headers are rewritten; all original index arithmetic is retained.
Runs on Linux metadata only, after the exact old evidence mirror is admitted.
"""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import importlib.util
import json
import platform
import sys

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = P / '0050-index-join-on112-20261102'
PROOF = P / '0050-canonical-final-join-20261102/complete-source-numeric-factor-join.json'
PROOF_SHA = None  # Supplied only from the completed source join saved-SHA receipt.
PRIOR = P / '0035-index-join-on112-20261102/original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json'
PRIOR_SHA = 'bef136552f6440069c8fe238778d9a75ec2a1e19b1221eef8d71fa6dbe4d0f42'
JOIN_SHA = '1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
REPORT = BASE / 'teacher1337-first0050-terminal-collection-20261102/readback/output/verification/sequence-numeric-result.json'


def sha(path):
    assert platform.system() == 'Linux' and not sys.flags.optimize
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_original():
    path = P / 'join_collected_teacher1337_receipt.py'
    assert sha(path) == JOIN_SHA
    assert sha(P / 'audit_collected_teacher1337_receipt.py') == 'abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
    spec = importlib.util.spec_from_file_location('original_index_join', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    assert original.audit.sha(original.audit.INDEX) == original.audit.INDEX_SHA
    return original


def validate_canonical_index_receipt(path):
    assert path == OUT / 'canonical0050-index-receipt.json'
    assert isinstance(PROOF_SHA, str) and len(PROOF_SHA) == 64 and all(c in '0123456789abcdef' for c in PROOF_SHA)
    assert sha(P/'0050-first-single-pass-preparation-20261102/join0050_canonical_source_receipt_db_binding_fix.py') == 'bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
    assert sha(PROOF) == PROOF_SHA
    proof = json.loads(PROOF.read_bytes())
    assert proof['kind'] == 'original0050_explicit_canonical_source_six_numeric_factor_join_v1'
    assert proof['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert proof['contract_SHA256'] == '9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4'
    assert proof['source_receipt_SHA256'] == '122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
    assert proof['original_numeric_report_check']['original_numeric_report_conditions_passed'] is True
    state=proof['original_terminal_identity']
    assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0
    assert state['StartedAt']=='2026-11-02T02:05:14.816563216Z'
    receipt = json.loads(path.read_bytes())
    assert receipt['kind'] == 'canonical0050_index_consumer_receipt_v1'
    assert receipt['sequence'] == proof['sequence'] == '0050'
    assert receipt['seed'] == proof['seed'] == 1337
    assert receipt['events'] == proof['events'] == 169
    assert receipt['observations'] == receipt['factor_rows'] == proof['factor_rows'] == 3895
    assert type(proof['labels']) is int and proof['labels'] > 0
    assert receipt['teacher_model_improvement_labels'] == proof['labels']
    assert receipt['canonical_source_numeric_factor_join'] == dict(path=str(PROOF), sha256=PROOF_SHA)
    assert proof['sequence_source_numeric_factor_join_passed'] is True
    assert proof['original_numeric_reader_unmodified'] is True
    assert proof['original_batch_source_reader_unmodified'] is True
    assert proof['numeric_or_model_reexecuted'] is False
    assert proof['Mac_payload_currentness_verified'] is False
    assert proof['original_reports_and_source_headers_rewritten'] is False
    assert proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and proof['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert receipt['target_report'] == str(REPORT)
    assert sha(REPORT) == receipt['target_report_SHA'] == proof['target_report_SHA256']
    report = json.loads(REPORT.read_bytes())
    assert report['original_database_sha256'] == 'd0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae'
    assert report['unchanged_six_oracles_complete'] is True
    assert report['sequence_id'] == '0050' and report['seed'] == 1337
    assert report['numeric']['targets']['labels'] == proof['labels']
    assert receipt['original_factor_report'] == proof['original_factor_report']
    assert receipt['original_factor_report']['rows'] == 3895
    assert receipt['original_factor_report']['atol'] == receipt['original_factor_report']['rtol'] == 1e-4
    assert receipt['legacy_headers_rewritten'] is False and receipt['Mac_payload_currentness_verified'] is False


def adapted_join(original):
    tree = ast.parse((P / 'join_collected_teacher1337_receipt.py').read_bytes())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'joined_index')
    candidate = copy.deepcopy(function)
    calls = [n for n in ast.walk(candidate) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and ast.unparse(n.func) == 'audit.audit']
    assert len(calls) == 1
    calls[0].func = ast.Name(id='validate_canonical_index_receipt', ctx=ast.Load())
    restored = copy.deepcopy(candidate)
    calls = [n for n in ast.walk(restored) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'validate_canonical_index_receipt']
    assert len(calls) == 1
    calls[0].func = ast.parse('audit.audit', mode='eval').body
    assert ast.dump(restored, include_attributes=False) == ast.dump(function, include_attributes=False)
    namespace = dict(vars(original))
    namespace['validate_canonical_index_receipt'] = validate_canonical_index_receipt
    exec(compile(ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[])),
                 '<explicit-canonical-source-index-dispatch>', 'exec', optimize=0), namespace)
    return namespace['joined_index']


def main():
    assert platform.system() == 'Linux' and not sys.flags.optimize
    original = load_original()
    prior = original.checked_prior(PRIOR, PRIOR_SHA)
    assert prior['full_scoped_qualified_sequences'] == 18
    assert prior['full_scoped_qualified_events'] == 2345 and prior['factor_qualified_rows'] == 56746
    assert isinstance(PROOF_SHA, str) and len(PROOF_SHA) == 64 and all(c in '0123456789abcdef' for c in PROOF_SHA)
    assert sha(P/'0050-first-single-pass-preparation-20261102/join0050_canonical_source_receipt_db_binding_fix.py') == 'bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
    assert sha(PROOF) == PROOF_SHA
    proof = json.loads(PROOF.read_bytes())
    assert proof['kind'] == 'original0050_explicit_canonical_source_six_numeric_factor_join_v1'
    assert proof['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert proof['contract_SHA256'] == '9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4'
    assert proof['source_receipt_SHA256'] == '122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
    assert proof['original_numeric_report_check']['original_numeric_report_conditions_passed'] is True
    state=proof['original_terminal_identity']
    assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0
    assert state['StartedAt']=='2026-11-02T02:05:14.816563216Z'
    receipt = dict(kind='canonical0050_index_consumer_receipt_v1', sequence='0050', seed=1337,
                   events=169, observations=3895, factor_rows=3895,
                   teacher_model_improvement_labels=proof['labels'], target_report=str(REPORT),
                   target_report_SHA=proof['target_report_SHA256'],
                   original_factor_report=proof['original_factor_report'],
                   canonical_source_numeric_factor_join=dict(path=str(PROOF), sha256=PROOF_SHA),
                   legacy_headers_rewritten=False, Mac_payload_currentness_verified=False)
    path = OUT / 'canonical0050-index-receipt.json'
    with path.open('x') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    validate_canonical_index_receipt(path)
    result = adapted_join(original)(prior, path)
    result.update(supersedes_current_index=str(PRIOR), supersedes_current_index_SHA=PRIOR_SHA,
                  join_entry=original.audit.ref(Path(__file__).resolve()),
                  original_join_entry=original.audit.ref(P / 'join_collected_teacher1337_receipt.py'),
                  original_checked_prior_unmodified=True,
                  original_index_arithmetic_and_all_other_statements_AST_identical=True,
                  only_audit_dispatch_uses_explicit_canonical_source_protocol=True)
    row = next(r for r in result['rows'] if r['sequence'] == '0050')
    row.update(current_source_protocol=proof['canonical_source_protocol']['protocol'],
               canonical_source_numeric_factor_join=dict(path=str(PROOF), sha256=PROOF_SHA),
               Mac_source_payload_currentness_not_claimed=True)
    output = OUT / 'original1337-nineteen-targets-nineteen-factors-current-source-join-20261102.json'
    assert result['full_scoped_qualified_sequences'] == 19 and result['full_scoped_qualified_events'] == 2514
    assert result['factor_qualified_rows'] == 60641
    assert result['full_scoped_qualified_labels'] == prior['full_scoped_qualified_labels'] + proof['labels']
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(output=str(output), sha256=sha(output),
                         complete_sequences=result['full_scoped_qualified_sequences'],
                         events=result['full_scoped_qualified_events'],
                         labels=result['full_scoped_qualified_labels'],
                         factors=result['factor_qualified_rows'],
                         original_checked_prior_unmodified=True, full46_accepted=False,
                         numeric_or_model_reexecuted=False, full_A_K_complete=False)))


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--proof-sha256',required=True);args=parser.parse_args()
    PROOF_SHA=args.proof_sha256
    main()
