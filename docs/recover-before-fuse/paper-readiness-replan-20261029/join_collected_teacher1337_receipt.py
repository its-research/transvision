"""Join a fully collected original teacher sequence without rerunning numerics.

Requires an explicit prior index digest. Writes a new index, preserving the old
one and every report. Full-cohort/training admission remains a separate gate.
"""
import argparse
import copy
import datetime
import json
from pathlib import Path
import audit_collected_teacher1337_receipt as audit


def checked_prior(path, expected_sha):
    path = audit.safe(path)
    assert audit.sha(path) == expected_sha
    value = audit.load(path)
    assert value['source_task'] == audit.TASK
    assert value['common_source_model_binding'] == audit.original_module().COMMON
    assert value['required_sequences'] == 46 and value['required_events'] == 7445
    assert value['all46_factor_rows_required'] == 229212
    for key in ('source_cohort', 'final_model_admission'):
        pin = value[key]
        assert audit.sha(audit.safe(pin['path'])) == pin['sha256']
    frozen = audit.load(audit.INDEX)
    original = {r['sequence']: r for r in frozen['rows']}
    assert len(value['rows']) == len(original) == 46
    assert {r['sequence'] for r in value['rows']} == set(original)
    for row in value['rows']:
        source = original[row['sequence']]
        for key in ('rank', 'events', 'original_final_model_forward_rows',
                    'original_database_SHA', 'original_database_bytes',
                    'source_inventory', 'source_inventory_SHA'):
            assert row[key] == source[key], key
        assert audit.sha(audit.safe(row['source_inventory'])) == row['source_inventory_SHA']
        if row['scoped_target_report_joined']:
            assert audit.sha(audit.safe(row['report'])) == row['report_SHA']
            assert audit.sha(audit.safe(row['audit'])) == row['audit_SHA']
        if row['factor_parity_accepted']:
            if 'factor_readback' in row:
                assert audit.sha(audit.safe(row['factor_readback'])) == row['factor_readback_SHA']
            else:
                pin = row['factor_proof']
                assert audit.sha(audit.safe(pin['path'])) == pin['sha256']
            factor = row['factor_report']
            assert factor['rows'] == row['original_final_model_forward_rows']
            assert factor['atol'] == factor['rtol'] == 1e-4
    return value


def joined_index(prior, receipt_path):
    # Original collection and original numerical assertions are prerequisites;
    # current checks reread small reports, not original multi-GB inputs.
    receipt_path = audit.safe(receipt_path)
    audit.audit(receipt_path)
    proof = audit.load(receipt_path)
    report = audit.load(proof['target_report'])
    output = copy.deepcopy(prior)
    row = next(r for r in output['rows'] if r['sequence'] == proof['sequence'])
    assert not row['scoped_target_report_joined']
    assert not row['factor_parity_accepted'], 'Already qualified; never double count'
    row.update(scoped_target_report_joined=True, factor_parity_accepted=True,
               source_payload_locality_not_inherited=True,
               source_format='source-bound compact typed storage',
               physical_database_SHA=report['compact_database_sha256'],
               physical_compact_SHA=report['compact_database_sha256'],
               report=proof['target_report'], report_SHA=proof['target_report_SHA'],
               audit=str(receipt_path), audit_SHA=audit.sha(receipt_path),
               teacher_model_improvement_labels=proof['teacher_model_improvement_labels'],
               factor_report=proof['original_factor_report'],
               factor_readback=str(receipt_path), factor_readback_SHA=audit.sha(receipt_path))
    rows = output['rows']
    targets = [r for r in rows if r['scoped_target_report_joined']]
    factors = [r for r in rows if r['factor_parity_accepted']]
    complete = [r for r in targets if r['factor_parity_accepted']]
    output.update(
        at=datetime.datetime.now().astimezone().isoformat(),
        kind='original46_current_source_model_target_factor_join_v1',
        joined_scoped_target_sequences=len(targets),
        joined_scoped_target_events=sum(r['events'] for r in targets),
        joined_target_labels=sum(r['teacher_model_improvement_labels'] for r in targets),
        joined_target_observations=sum(r['original_final_model_forward_rows'] for r in targets),
        remaining_target_sequences=46-len(targets),
        factor_parity_accepted_sequences=len(factors),
        factor_rows_accepted=sum(r['original_final_model_forward_rows'] for r in factors),
        factor_qualified_sequences=len(factors),
        factor_qualified_rows=sum(r['original_final_model_forward_rows'] for r in factors),
        remaining_factor_sequences=46-len(factors),
        full_scoped_qualified_sequences=len(complete),
        full_scoped_qualified_events=sum(r['events'] for r in complete),
        full_scoped_qualified_labels=sum(r['teacher_model_improvement_labels'] for r in complete),
        full_scoped_qualified_sequence_ids=sorted(r['sequence'] for r in complete),
        target_only_pending_factors=sorted(r['sequence'] for r in targets if not r['factor_parity_accepted']),
        full46_accepted=False, full46_targets_accepted=False,
        priority_training_admitted=False, full_A_K_complete=False,
        new_numeric_execution=False, no_experiment_started_by_this_join=True,
        prior_reports_untouched=True, source_deleted=False)
    output['new_completed_source_proofs'].append(dict(path=str(receipt_path), sha256=audit.sha(receipt_path)))
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prior', type=Path, required=True)
    ap.add_argument('--prior-sha256', required=True)
    ap.add_argument('--receipt', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    prior = checked_prior(args.prior, args.prior_sha256)
    result = joined_index(prior, args.receipt)
    result['supersedes_current_index'] = str(args.prior.absolute())
    result['supersedes_current_index_SHA'] = args.prior_sha256
    result['join_entry'] = audit.ref(Path(__file__).resolve())
    output = audit.safe(args.output)
    with output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(dict(output=str(output), sha256=audit.sha(output),
                         complete_sequences=result['full_scoped_qualified_sequences'],
                         full46_accepted=False)))


if __name__ == '__main__':
    main()
