"""Audit the frozen priority consumer against the actual mixed teacher sources.

This does not execute export, target recomputation, model fitting or a failed
control retry. An expected refusal by the unmodified source-role gate is an
interface finding, not permission to substitute identities or skip the gate.
"""
from pathlib import Path
import ast
from collections import Counter
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
SOURCE = Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source')
MAIN = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-forest-seed3407-after-prefetch-continuation-v1-20261005')


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read_ref(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())


def literal(tree, name):
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))


def main():
    destination = HERE / 'consumer-interface-audit-20261029.json'
    assert not destination.exists()
    pins_file = HERE / 'source-pins.json'
    assert ref(pins_file)['sha256'] == 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa'
    pins = json.loads(pins_file.read_bytes())
    manifest = read_ref(pins['inputs']['manifest'])
    readiness = read_ref(pins['inputs']['consumer_readiness'])
    originals = {row['path']: row for row in readiness['source_files']}
    trainer = SOURCE / 'transvision/models/event_track_v2x/exclusive_allocation_training.py'
    gate = trainer.with_name('exclusive_priority_admission.py')
    exporter = SOURCE / 'tools/event_track_v2x/train_exclusive_paper_priority.py'
    for path in (trainer, gate, exporter):
        assert ref(path) == originals[str(path)]
    trainer_ast = ast.parse(trainer.read_bytes())
    gate_source = gate.read_text()
    gate_ast = ast.parse(gate_source)
    source_names = literal(trainer_ast, 'SOURCES')
    training_only = literal(gate_ast, 'TRAINING_ONLY')
    allocation_refs = [ref(trainer.parent / name) for name in source_names]
    for item in allocation_refs:
        assert item == originals[item['path']]
    consumer_sources = {str(Path(row['path']).relative_to(SOURCE)): row['sha256'] for row in allocation_refs}
    nodes = [node for node in gate_ast.body if isinstance(node, ast.FunctionDef)
             and node.name in ('require', 'verify_teacher_sources')]
    assert len(nodes) == 2
    namespace = dict(TRAINING_ONLY=training_only)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 '<unchanged-frozen-source-role-gate>', 'exec'), namespace)
    producer_maps = manifest['source_bindings']['expected_runtime_sources_by_producer']
    producer_counts = dict(Counter(row['source_task'] for row in manifest['rows']))
    assert producer_counts == pins['expected']['production_source_counts']
    findings = []
    for task, source_map in producer_maps.items():
        mismatches = [dict(path=name, frozen_consumer_sha256=digest, producer_sha256=source_map.get(name))
                      for name, digest in consumer_sources.items()
                      if name not in training_only and source_map.get(name) != digest]
        assert mismatches and not training_only.intersection(source_map)
        try:
            namespace['verify_teacher_sources'](source_map, consumer_sources)
        except ValueError as exc:
            assert str(exc) == 'executed teacher feature or solver sources differ'
            result = dict(accepted=False, rejection=str(exc))
        else:
            raise AssertionError('Unexpected admission: preserve actual mixed source identities')
        findings.append(dict(producer_task=task, sequence_count=producer_counts[task],
                             registered_runtime_source_count=len(source_map),
                             source_map_basis='actual per-producer maps in SHA-pinned candidate input manifest',
                             differing_consumer_runtime_files=mismatches,
                             unchanged_original_source_gate=result))
    assert sorted(len(row['differing_consumer_runtime_files']) for row in findings) == [2, 5]
    main_file = MAIN / 'independent-acceptance/acceptance.json'
    byte_index_file = MAIN / 'byte-qualification.json'
    byte_index_ref = ref(byte_index_file)
    assert byte_index_ref['sha256'] == 'e9212110879af7102d947cf8be37f82d9225b514f73d8814b9e9f4b01ea98ae6'
    byte_index = json.loads(byte_index_file.read_bytes())
    byte_file = Path(byte_index['receipt'])
    main_ref, byte_ref = ref(main_file), ref(byte_file)
    published = manifest['published_plan']
    assert main_ref['sha256'] == published['final_main_acceptance_sha256']
    assert byte_ref['sha256'] == published['final_main_byte_admission_sha256'] == byte_index['sha256']
    main_report, byte_report = json.loads(main_file.read_bytes()), json.loads(byte_file.read_bytes())
    assert main_report['kind'] == literal(gate_ast, 'MAIN_KIND')
    assert byte_report['kind'] == literal(gate_ast, 'BYTE_KIND')
    assert main_report['driver_freeze_sha256'] == literal(gate_ast, 'MAIN_FREEZE')
    assert main_report['seed'] == byte_report['seed'] == published['seed'] == 3407
    assert main_report['byte_admission_sha256'] == byte_ref['sha256']
    assert main_report['task_id'] == byte_report['task_id'] and main_report['recipe_sha256'] == byte_report['recipe_sha256']
    assert main_report['final_model_sha256'] == byte_report['final_model_sha256'] == published['final_refit_model_sha256']
    assert main_report['checkpoint_sha256'] == byte_report['final_checkpoint_sha256'] == published['checkpoint']['sha256']
    assert main_report['completed_sequences'] == 46 and main_report['completed_events'] == 7445
    assert byte_report['all_registered_bytes_verified'] and byte_report['all_46_sequences_7445_events_and_final_model_factor_nodes_verified']
    sequences = byte_report['sequences']
    assert len(sequences) == len({row['sequence_id'] for row in sequences}) == 46
    assert sum(row['events'] for row in sequences) == 7445
    assert {row['sequence_id'] for row in sequences} == {row['sequence_id'] for row in manifest['rows']}
    assert main_report['rows'] == readiness['factor_rows_distinct_namespace'] == 223355
    assert main_report['atol'] == main_report['rtol'] == 1e-8
    assert not main_report['full_forest_accepted'] and not main_report['paper_performance_complete']
    source_checks = []
    for fn in gate_ast.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in ('validate', 'verify_teacher_sources', 'verify_exported'):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'require':
                source_checks.append(dict(function=fn.name, line=node.lineno,
                                          condition=ast.get_source_segment(gate_source, node.args[0]),
                                          diagnostic=ast.get_source_segment(gate_source, node.args[1])))
    legacy_fields = ('status', 'files', 'fixture', 'completed_events', 'completed_sequences')
    result = dict(
        kind='mixed_teacher_frozen_priority_consumer_interface_audit_v1',
        at=datetime.datetime.now().astimezone().isoformat(), audit_entry=ref(__file__),
        source_pins=ref(pins_file), candidate_manifest=pins['inputs']['manifest'],
        frozen_trainer=ref(trainer), frozen_gate=ref(gate), frozen_exporter=ref(exporter),
        current_consumer_readiness=pins['inputs']['consumer_readiness'], allocation_source_files=allocation_refs,
        actual_producer_findings=findings, original_gate_conditions=source_checks,
        original_gate_condition_count=len(source_checks),
        unchanged_legacy_consumer_directly_compatible=False,
        original_training_only_modules=sorted(training_only),
        actual_receipt_kind=manifest['receipt']['kind'],
        legacy_direct_receipt_fields_missing=[field for field in legacy_fields if field not in manifest['receipt']],
        storage_adapter_required=True, canonical_existing_groups_already_qualified_as_source_format=True,
        original_four_admission_files=sorted(literal(gate_ast, 'FILES')),
        reusable_main_lineage=dict(main=main_ref, byte=byte_ref, byte_index=byte_index_ref, sequence_count=46, events=7445,
                                  factor_rows=223355, model=main_report['final_model_sha256'],
                                  checkpoint=main_report['checkpoint_sha256'],
                                  original_tolerance=[1e-8, 1e-8],
                                  scope='Existing declared main semantics and byte receipts revalidated; no new numerical run.',
                                  full_forest_accepted=False, paper_performance_complete=False),
        complete_teacher_target_and_collection_admission_created=False,
        full46_numeric_index_consumed=False, current_numeric_join_required=True,
        target_oracle_or_model_executed=False, legacy_exporter_executed=False,
        frozen_sources_or_gate_modified=False, report_headers_rewritten=False,
        source_namespace_substitution_permitted=False, priority_training_admitted=False,
        new_qualified_sequences=0, historical_failure_retried=False,
        next_actions=[
            'After45 current independent target reports and original0087 fully join, preserve each producer and verifier identity.',
            'Construct the current source-aware target and collection admission with every original model/cache/event/configuration/tolerance predicate retained; do not label a merged source map as executed by both producers.',
            'Qualify the mixed-source compact-storage consumer and original full exported manifest without changing training math, feature order, labels or37/9 split.',
            'Require matching Linux runtime and applicable publication/execution approval before ten-epoch fitting.'
        ])
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    assert json.loads(destination.read_bytes()) == result
    print(json.dumps(dict(report=ref(destination), producer_difference_counts={r['producer_task']:len(r['differing_consumer_runtime_files']) for r in findings},
                          original_gate_conditions=len(source_checks), main_lineage_revalidated=True,
                          direct_legacy_consumer_compatible=False, numerical_acceptance=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
