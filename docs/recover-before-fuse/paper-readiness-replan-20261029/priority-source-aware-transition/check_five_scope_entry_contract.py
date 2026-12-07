"""Source/collector admission controls; no real numerical oracle executes."""
import ast
import copy
import json
from pathlib import Path

import run_original_five_scopes_once as entry


def main():
    out = entry.HERE / 'five-scope-entry-controls-20261029.json'
    assert not out.exists()
    contract = entry.prepare_contract()
    original = entry.read_ref(contract['target_report'])
    rejections = []
    changes = {
        'different_source': lambda r: r.update(source_task='not-original'),
        'different_database': lambda r: r.update(database_sha256='0'*64),
        'incomplete_events': lambda r: r.update(events=19),
        'different_model': lambda r: r['original_factors']['reference_binding'].update(final_model_sha256='0'*64),
        'relaxed_target_tolerance': lambda r: r['numeric'].update(atol=1e-4),
        'relaxed_factor_tolerance': lambda r: r['original_factors'].update(rtol=1e-3),
        'missing_trajectory_operation_proof': lambda r: r['trajectory'].update(all_probe_operations_and_charged_steps_reconstructed=False),
        'missing_labels': lambda r: r['trajectory'].update(labels=17306),
    }
    for name, mutate in changes.items():
        altered = copy.deepcopy(original)
        mutate(altered)
        try:
            entry.validate_target(altered, contract['sequence'], contract['request'])
        except AssertionError:
            rejections.append(name)
        else:
            raise AssertionError('tampered target was accepted: ' + name)
    for name in ('run_original_five_scopes_once.py', 'collect_original_five_scopes_once.py'):
        ast.parse((entry.HERE / name).read_bytes())
    assert entry.ref(entry.TARGET) == contract['target_report']
    report = dict(kind='five_scope_entry_source_and_tamper_controls_v1', at=entry.now(),
        runner=entry.ref(entry.__file__), collector=entry.ref(entry.HERE/'collect_original_five_scopes_once.py'),
        controls_entry=entry.ref(__file__), original_target=contract['target_report'],
        real_source_model_archive_and_five_scope_contract_preflight_passed=True,
        rejected_mutations=rejections, numerical_oracles_executed=False,
        real_sequence_admitted=False, current_live_tasks_changed=False)
    entry.write(out, report)
    print(json.dumps(dict(report=entry.ref(out), rejected_mutations=len(rejections), real_numeric_execution=False)))


if __name__ == '__main__':
    main()
