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
OUT = P / '0025-index-join-on112-20261102'
PROOF = P / '0025-canonical-final-join-20261102/complete-source-numeric-factor-join.json'
PROOF_SHA = 'a918b0368657d35999eba033ebf0f55e4fc151c79b64627ed9b79bc1e3f3cad9'
PRIOR = P / 'original1337-sixteen-targets-sixteen-factors-current-source-join-20261101.json'
PRIOR_SHA = 'd6465e845dbbb29cca1cdec5868cd891baca3aee87b7ca3492858786df45e7af'
JOIN_SHA = '1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
REPORT = BASE / 'teacher1337-0025-single-pass-repair-terminal-collection-20261101/readback/output/verification/sequence-numeric-result.json'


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
    assert path == OUT / 'canonical0025-index-receipt.json'
    assert sha(PROOF) == PROOF_SHA
    proof = json.loads(PROOF.read_bytes())
    receipt = json.loads(path.read_bytes())
    assert receipt['kind'] == 'canonical0025_index_consumer_receipt_v1'
    assert receipt['sequence'] == proof['sequence'] == '0025'
    assert receipt['seed'] == proof['seed'] == 1337
    assert receipt['events'] == proof['events'] == 172
    assert receipt['observations'] == receipt['factor_rows'] == proof['factor_rows'] == 3936
    assert receipt['teacher_model_improvement_labels'] == proof['labels'] == 147959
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
    assert report['original_database_sha256'] == '749ea0db5e61af16f8f8e2b0c1402f18d1ab7498f2a69a60cd4aa20cd096cc87'
    assert report['unchanged_six_oracles_complete'] is True
    assert receipt['original_factor_report'] == proof['original_factor_report']
    assert receipt['original_factor_report']['rows'] == 3936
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
    assert prior['full_scoped_qualified_sequences'] == 16
    assert sha(PROOF) == PROOF_SHA
    proof = json.loads(PROOF.read_bytes())
    receipt = dict(kind='canonical0025_index_consumer_receipt_v1', sequence='0025', seed=1337,
                   events=172, observations=3936, factor_rows=3936,
                   teacher_model_improvement_labels=proof['labels'], target_report=str(REPORT),
                   target_report_SHA=proof['target_report_SHA256'],
                   original_factor_report=proof['original_factor_report'],
                   canonical_source_numeric_factor_join=dict(path=str(PROOF), sha256=PROOF_SHA),
                   legacy_headers_rewritten=False, Mac_payload_currentness_verified=False)
    path = OUT / 'canonical0025-index-receipt.json'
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
    row = next(r for r in result['rows'] if r['sequence'] == '0025')
    row.update(current_source_protocol=proof['canonical_source_protocol']['protocol'],
               canonical_source_numeric_factor_join=dict(path=str(PROOF), sha256=PROOF_SHA),
               Mac_source_payload_currentness_not_claimed=True)
    output = OUT / 'original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json'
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
    main()
