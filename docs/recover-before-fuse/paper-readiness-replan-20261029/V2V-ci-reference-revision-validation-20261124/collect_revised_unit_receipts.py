"""Collect verified inputs for the revised strict join, including partial sets."""
import json

from prepare_control_census import ClearML, ROOT, digest, encoded, metadata_for, save_once

ROUTES = {
    'raw-factors': ('raw', 'factors'), 'structure-causal': ('structure', 'causal'),
    'conditional-action': ('conditional_action_search',), 'fresh-state': ('fresh_state',),
}
FLAGS = {
    'raw': ('complete_original_sequence', 'all_203_features_and_world_state_values_bound_to_raw_cache'),
    'factors': ('independent_logits_and_factors_recomputed',),
    'structure': ('strict_explicit_residual_partition_pass', 'declared_fixed_support_coverage_pass',
                  'all_padded_mass_arithmetic_independently_verified'),
    'causal': ('all_cumulative_raw_factor_commit_digests_verified', 'all_admitted_information_and_arrivals_before_decision', 'no_old_factor_rescore'),
    'conditional_action_search': ('all_selected_actions_raw_support_legal', 'bounded_search_gap_and_shared_budget_verified', 'own_selected_state_export_verified'),
    'fresh_state': ('stored_states_and_chosen_outputs_checked',),
}


def fetch(c, task, key, directory):
    art = metadata_for(task, key)
    raw = c.read_artifact(art)
    assert len(raw) == art['content_size'] and digest(raw) == art['hash']
    save_once(directory / (art['hash'] + '.json'), raw)
    return json.loads(raw), dict(task=task['id'], key=key, bytes=len(raw), sha256=art['hash'])


def main():
    assert __debug__
    c = ClearML()
    output = ROOT/'revised-receipt-readbacks'
    output.mkdir(exist_ok=True)
    ref = digest((ROOT/'project-acceptance-reference.json').read_bytes())
    registrations = {label:json.loads((ROOT/f'revised-{label}-task.json').read_bytes()) for label in ROUTES}
    placement = ROOT/'revised-conditional-action-3090-task.json'
    if placement.exists():
        alt = json.loads(placement.read_bytes())
        assert alt['parent'] == registrations['conditional-action']['task']
        registrations['conditional-action'] = alt
    tasks = {}
    for label, reg in registrations.items():
        task = c.get_task(reg['task'])
        assert task['parent'] == reg['parent'] and reg['reference_sha256'] == ref
        assert digest(task['script']['diff'].encode()) == reg['source_sha256']
        tasks[label] = task
    for spec in registrations['raw-factors']['specs']:
        n, case = spec['unit'], spec['spec']
        rec, readback = fetch(c, tasks['raw-factors'], f'unit{n}-independent-archive-readback', output)
        assert rec['all_event_ids_and_serialized_outputs_verified'] is True
        assert (rec['unit'],rec['reference_sha256'],rec['pair_sha256']) == (n,ref,spec['pair_sha256'])
        assert rec['archive'] == spec['archive'] and rec['producer'] == spec['producer']
        assert (rec['events'],rec['factor_rows']) == (case['events'],case['expected_original_factor_rows'])
        found = {}
        join_input_gaps = {}
        for label, kinds in ROUTES.items():
            task = tasks[label]
            keys = {a['key'] for a in task['execution'].get('artifacts', [])}
            for kind in kinds:
                key = f'unit{n}-independent-{kind}'
                if key not in keys:
                    continue
                doc, pin = fetch(c, task, key, output)
                binding, result = doc.get('binding',doc), doc.get('result',doc)
                assert binding['database_sha256'] == rec['database']['sha256']
                assert all(result[k] is True for k in FLAGS[kind])
                if kind in ('raw','factors'):
                    assert all(result[k] == case[k] for k in ('sequence_id','seed','delay_us'))
                    assert result['rows'] == rec['factor_rows']
                else:
                    assert binding['kind'] == kind
                if kind != 'factors':
                    assert result['events'] == rec['events']
                if kind == 'fresh_state':
                    assert binding['reference_sha256'] == ref
                    from build_revised_fresh import sources
                    from parallel_receipt_checks import check_revised_shards
                    check_revised_shards(doc, sources(), n)
                    missing_fields = sorted({'database', 'automatic_retry'} - binding.keys())
                    if missing_fields:
                        join_input_gaps[kind] = missing_fields
                    else:
                        assert binding['automatic_retry'] is False
                found[kind] = pin
        if 'factors' in found:
            factor = json.loads((output/(found['factors']['sha256']+'.json')).read_bytes())
            assert factor['raw_report_sha256'] == found['raw']['sha256']
            assert factor['checkpoint_sha256'] == case['checkpoint_sha256']
            assert factor['atol'] == factor['rtol'] == 1e-4
        record = encoded(dict(unit=n,reference_sha256=ref, archive_readback=readback,
                              database=rec['database'], checks=found, join_input_gaps=join_input_gaps, missing=sorted(FLAGS.keys()-found.keys())))
        save_once(output/f'unit{n}-{digest(record)}.json', record)
        print(n, sorted(found), 'missing', sorted(FLAGS.keys()-found.keys()))


if __name__ == '__main__':
    main()
