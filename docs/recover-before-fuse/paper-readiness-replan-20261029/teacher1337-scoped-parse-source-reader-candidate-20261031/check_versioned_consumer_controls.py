"""Metadata fixture controls only; no real0010 audit, index join, or oracle run.

The0029 report values are copied into synthetic protocol fixtures. They never
claim to be an0010 collection. The real source reader rejects0029 by design.
"""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_collected_parser_receipt_candidate as candidate
import join_collected_parser_receipt_candidate as joiner

COLLECTION = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-first0029-terminal-collection-20261030T2022')
RECEIPT = COLLECTION / 'first0029-complete-source-target-factor-readback.json'
V = COLLECTION / 'readback/output/verification'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    original = candidate.original
    docs = [original.load(RECEIPT),
            original.load(COLLECTION / 'readback/first0029-complete-cache-candidate-contract.json'),
            original.load(V / 'sequence-numeric-result.json'),
            original.load(V / 'original-factors.json'),
            original.load(V / 'independent-storage.json'),
            original.load(V / 'terminal.json'),
            next(r for r in original.load(original.INDEX)['rows'] if r['sequence'] == '0029')]
    common = original.original_module()
    expected = original.semantic_gates(*copy.deepcopy(docs), common)
    fixture = copy.deepcopy(docs)
    fixture[2].pop('unchanged_six_oracles_complete')
    fixture[2]['original_six_checks_complete_with_source_bound_parser'] = True
    source_fixture = dict(protocol='source_bound_per_tree_jumps_parse_once_v1',
                          sequence='0029', contract_sha256=fixture[2]['contract_sha256'],
                          original_numeric_predicates_not_replaced=True,
                          synthetic_fixture_only=True)
    assert candidate._scoped_semantic_gates(*fixture, common, source_fixture) == expected
    cases = ['copied0029_synthetic_protocol_fixture_preserves_all_original_numeric_postconditions']
    changes = [
        (0, ['actual_container_exit_code'], 1),
        (0, ['actual_SSH_exit_code'], 1),
        (0, ['all7_original_source_members_current_SHA_reread'], False),
        (0, ['registered_original_archive_size_SHA_refreshed'], False),
        (0, ['original_six_numeric_oracles_passed'], False),
        (0, ['semantic_ATOL_RTOL'], [1e-7, 1e-7]),
        (0, ['factor_ATOL_RTOL'], [1e-3, 1e-3]),
        (0, ['factor_rows'], 3350),
        (1, ['task_id'], 'other-production-source'),
        (1, ['expected_events'], 177),
        (2, ['sequence_id'], '0010'),
        (2, ['original_database_sha256'], '0'*64),
        (2, ['original_six_checks_complete_with_source_bound_parser'], False),
        (2, ['numeric', 'runtime_raw_cache203_context', 'final_model_sha256'], '0'*64),
        (2, ['numeric', 'action', 'capacity_undecided_counted_as_optimal'], True),
        (2, ['numeric', 'fresh_state', 'rtol'], 1e-7),
        (3, ['factor_report', 'rows'], 3350),
        (4, ['all_raw_witness_SHA_pass'], False),
        (5, ['status'], 'running'),
    ]
    for index, keys, value in changes:
        altered = copy.deepcopy(fixture)
        target = altered[index]
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        try:
            candidate._scoped_semantic_gates(*altered, common, source_fixture)
        except (AssertionError, KeyError, ValueError):
            cases.append('reject_document_%d_%s' % (index, '.'.join(keys)))
        else:
            raise AssertionError(('accepted tamper', index, keys))
    for key, value in [('protocol', 'legacy'), ('sequence', '0010'),
                       ('contract_sha256', '0'*64),
                       ('original_numeric_predicates_not_replaced', False)]:
        altered = dict(source_fixture, **{key: value})
        try:
            candidate._scoped_semantic_gates(*copy.deepcopy(fixture), common, altered)
        except (AssertionError, KeyError, ValueError):
            cases.append('reject_source_fixture_' + key)
        else:
            raise AssertionError(('accepted source tamper', key))
    relative = copy.deepcopy(fixture)
    relative[3]['factor_report']['max_abs_error'] = 2e-4
    relative[0]['original_factor_report']['max_abs_error'] = 2e-4
    candidate._scoped_semantic_gates(*relative, common, source_fixture)
    cases.append('original_relative_tolerance_not_replaced_by_absolute_only_gate')
    assert candidate.source.contract_filename('0010') == candidate.source.CONTRACT_NAME
    try:
        candidate.source.contract_filename('0029')
    except ValueError:
        cases.append('real_source_dispatch_rejects_fixture0029_unreviewed_case')
    else:
        raise AssertionError('fixture case escaped into real source dispatch')
    assert joiner.joined_index.__code__ is joiner.original.joined_index.__code__
    cases.append('index_join_counts_and_gates_use_exact_original_code_object')
    assert candidate.sha(candidate.P/'audit_collected_teacher1337_receipt.py') == candidate.ORIGINAL_AUDIT_SHA
    cases.append('original_auditor_source_unchanged')
    assert candidate.TRANSFORM_PROOF['all_other_original_semantic_assertions_AST_identical']
    assert candidate.TRANSFORM_PROOF['original_common_numeric_postconditions_call_retained']
    assert candidate.TRANSFORM_PROOF['only_original_audit_changes_are_filename_and_extra_strict_source_evidence']
    cases.append('inverse_AST_proves_only_protocol_filename_and_source_evidence_changes')
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
                  kind='teacher1337_versioned_parser_consumer_metadata_controls_v1',
                  entries=[ref(HERE/n) for n in ('audit_collected_parser_receipt_candidate.py',
                                               'join_collected_parser_receipt_candidate.py',
                                               'scoped_parse_source_reader.py',
                                               'check_versioned_consumer_controls.py')],
                  fixture_source=ref(RECEIPT),
                  cases=cases, case_count=len(cases), all_controls_passed=True,
                  transformation=candidate.TRANSFORM_PROOF,
                  synthetic_protocol_fixtures_only=True,
                  copied0029_metadata_is_not0010_source_evidence=True,
                  real0010_collected_receipt_available=False,
                  actual_receipt_audit_or_index_join_executed=False,
                  model_or_numerical_oracle_executed=False,
                  original_consumers_modified=False,
                  Linux_or_real0010_runtime_qualified=False,
                  new_qualified_sequences=0,
                  numerical_or_full_teacher_admission=False)
    with (HERE/'versioned-consumer-metadata-controls.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(controls_passed=len(cases), real_numeric_execution=False,
                         actual0010_or_index_join_executed=False)))


if __name__ == '__main__':
    main()
