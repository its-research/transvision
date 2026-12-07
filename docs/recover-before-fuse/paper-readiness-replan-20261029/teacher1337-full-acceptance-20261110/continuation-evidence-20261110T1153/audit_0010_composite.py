"""Explicit 0010 composite provenance; retain original numerical predicates.

The old numeric container remains failed. Its complete six-check result and the
separately completed source-bound factor repair are checked as two components.
Failed scratch is preserved, never described as successfully released.
"""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import sys

P = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
HERE = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
AUDIT_SHA = 'abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
PARSER_SHA = 'dfb90669ea63e6040679203c93326ae9938843072cf601eac4c5c6232aa7637b'
FAILED = '6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1'
REPAIR = '93cd14a083eeb5b1e56d6527254bb9d5b0e482e2b5583bac54467c11dc180b90'
PINS = {'numeric_result_sha256': '5a58086b49a7f99952f7bcc666679ea1e967b4bd218954a271f677c6226dc5f6',
        'independent_storage_sha256': '5f9051b5c52412e46b59a290849aad9414dc981c67f6bb0f5208cb90692f70e3',
        'factor_result_sha256': 'b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b',
        'original_failure_sha256': 'a06e4e60d6b28d3e94c515530689718fdf66afd118a8cae772595fd9ee63ef5b'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def component_execution(proof, terminal, report, factor):
    assert proof['sequence'] == '0010'
    assert proof['collection_protocol'] == 'original_failed_six_plus_completed_factor_repair_v1'
    assert 'actual_container_exit_code' not in proof and 'actual_SSH_exit_code' not in proof
    assert type(proof['actual_local_collection_exit_code']) is int and proof['actual_local_collection_exit_code'] == 0
    assert type(proof['original_numeric_exit_code']) is int and proof['original_numeric_exit_code'] == 1
    assert type(proof['factor_repair_exit_code']) is int and proof['factor_repair_exit_code'] == 0
    assert proof['legacy_SSH_transport_used'] is False
    assert terminal['kind'] == '0010_explicit_two_component_terminal_v1'
    assert terminal['original_numeric_container'] == proof['original_numeric_container'] == FAILED
    assert terminal['factor_repair_container'] == proof['factor_repair_container'] == REPAIR
    assert type(terminal['original_numeric_exit_code']) is int and terminal['original_numeric_exit_code'] == 1
    assert type(terminal['factor_repair_exit_code']) is int and terminal['factor_repair_exit_code'] == 0
    assert terminal['original_failed_attempt_preserved'] is True and terminal['same_single_numeric_attempt'] is False
    assert terminal['original_failed_scratch_preserved'] is True
    assert terminal['original_scratch_released'] is False
    assert terminal['six_oracles_reexecuted'] is False
    for name, pin in PINS.items():
        assert terminal[name] == pin
    assert proof['target_report_SHA'] == PINS['numeric_result_sha256']
    assert report['original_six_checks_complete_with_source_bound_parser'] is True
    assert report.get('unchanged_six_oracles_complete') is not True
    assert factor['factor_report'] == proof['original_factor_report']
    assert proof['original7_source_proof']['all7_full_source_SHA_passed_on112'] is True
    assert proof['original7_source_proof']['exact_EOF'] is True
    assert type(proof['source_client']['actual_client_exit_code']) is int and proof['source_client']['actual_client_exit_code'] == 0
    assert proof['source_client']['source_metadata_stable'] is True
    assert proof['source_client']['Mac_SHA_or_numeric_computation'] is False
    return True


def shape(node):
    return ast.dump(node, include_attributes=False)


def transform(raw):
    assert hashlib.sha256(raw).hexdigest() == AUDIT_SHA
    tree = ast.parse(raw)
    original_gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'semantic_gates')
    gate = copy.deepcopy(original_gate)
    gate.args.args.append(ast.arg(arg='source_evidence'))
    replacements = [
        ("proof['actual_container_exit_code'] == proof['actual_SSH_exit_code'] == 0",
         'component_execution(proof, terminal, report, factor) is True'),
        ("terminal['status'] == 'completed'", "terminal['status'] == 'composite_six_and_factor_checked'"),
        ("terminal['sequence_numeric_passed'] is True", "terminal['six_and_factor_components_passed'] is True"),
        ("terminal['verified_scratch_released'] is True", "terminal['original_failed_scratch_preserved'] is True"),
        ("report['unchanged_six_oracles_complete'] is True",
         "source_evidence['protocol'] == 'source_bound_per_tree_jumps_parse_once_v1' and source_evidence['sequence'] == sid and source_evidence['contract_sha256'] == report['contract_sha256'] and source_evidence['original_numeric_predicates_not_replaced'] is True and report['original_six_checks_complete_with_source_bound_parser'] is True")]
    def change(fn, before, after):
        matches = [n for n in ast.walk(fn) if isinstance(n, ast.Assert) and shape(n.test) == shape(ast.parse(before, mode='eval').body)]
        assert len(matches) == 1, before
        matches[0].test = ast.parse(after, mode='eval').body
    for before, after in replacements:
        change(gate, before, after)
    restored = copy.deepcopy(gate)
    restored.args.args.pop()
    for before, after in reversed(replacements):
        change(restored, after, before)
    assert shape(restored) == shape(original_gate)
    original_audit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'audit')
    audit = copy.deepcopy(original_audit)
    assignment = next(n for n in ast.walk(audit) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'cp' for t in n.targets))
    old_filename = copy.deepcopy(assignment.value)
    assignment.value = ast.parse('root / source.contract_filename(sid)', mode='eval').body
    names = [n for n in ast.walk(audit) if isinstance(n, ast.Constant) and n.value == 'terminal.json']
    assert len(names) == 2
    for n in names:
        n.value = 'composite-terminal.json'
    call = next(n for n in ast.walk(audit) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'semantic_gates')
    call.args.append(ast.parse('source.read_collected_source(root, pins)', mode='eval').body)
    reverse = copy.deepcopy(audit)
    assignment = next(n for n in ast.walk(reverse) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'cp' for t in n.targets))
    assignment.value = old_filename
    for n in ast.walk(reverse):
        if isinstance(n, ast.Constant) and n.value == 'composite-terminal.json':
            n.value = 'terminal.json'
    next(n for n in ast.walk(reverse) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'semantic_gates').args.pop()
    assert shape(reverse) == shape(original_audit)
    proof = dict(original_audit_source_SHA256=AUDIT_SHA,
                 explicit_provenance_and_parser_assertion_replacements=5,
                 original_all_other_semantic_assertions_AST_identical=True,
                 original_common_numeric_postconditions_call_retained=True,
                 entire_original_semantic_and_audit_functions_reverse_AST_equal=True,
                 old_reports_rewritten=False, failed_attempt_made_successful=False,
                 failed_scratch_deleted=False)
    return ast.fix_missing_locations(ast.Module(body=[gate, audit], type_ignores=[])), proof


def install(original):
    assert sys.platform == 'linux' and not sys.flags.optimize
    path = P / 'audit_collected_teacher1337_receipt.py'
    assert digest(path) == AUDIT_SHA
    source_path = HERE / 'scoped_parse_source_reader.py'
    assert digest(source_path) == PARSER_SHA
    spec = importlib.util.spec_from_file_location('frozen0010_scoped_parser_evidence', source_path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    code, proof = transform(path.read_bytes())
    ns = dict(vars(original))
    ns.update(component_execution=component_execution, source=source)
    exec(compile(code, '<explicit0010-two-component-audit>', 'exec', optimize=0), ns)
    def strict_audit(proof_path):
        proof_path = original.safe(proof_path)
        receipt = original.load(proof_path)
        root = original.safe(proof_path.parent / 'readback')
        verification = root / 'output/verification'
        assert digest(verification / 'original-factors.json') == PINS['factor_result_sha256']
        assert digest(verification / 'failure.json') == PINS['original_failure_sha256']
        source_file = root / 'provenance/complete-source-seven.json'
        client_file = root / 'provenance/actual-client-terminal.json'
        preparation = root / 'provenance/original7-source-preparation.json'
        assert digest(source_file) == receipt['source_stream_proof_SHA']
        assert digest(client_file) == receipt['source_client_SHA256']
        assert digest(preparation) == '8563160ae7111d8cee91b89c68a9beb5cf8fd8275d0e2413482fa3b5e22a062f'
        stream = original.load(source_file)
        client = original.load(client_file)
        assert stream == receipt['original7_source_proof'] and client == receipt['source_client']
        expected = original.load(preparation)['original_files']
        assert len(expected) == len(stream['files']) == len(client['source_before_metadata']) == 7
        assert stream['files'] == [{k: row[k] for k in ('path', 'bytes', 'sha256')} for row in expected]
        assert client['source_before_metadata'] == client['source_after_metadata']
        assert client['send_error'] is None and client['metadata_error'] is None
        for row, meta in zip(expected, client['source_before_metadata']):
            assert meta['logical_path'] == row['path'] and meta['bytes'] == row['bytes']
        result = ns['audit'](proof_path)
        result.update(verification_source_protocol='source_bound_per_tree_jumps_parse_once_v1',
                      collection_protocol=receipt['collection_protocol'],
                      original_failed_attempt_preserved=True, failed_scratch_preserved=True,
                      composite_source_adapter=original.ref(Path(__file__)),
                      protocol_transform_proof=proof)
        return result
    original.audit = strict_audit
    return proof
