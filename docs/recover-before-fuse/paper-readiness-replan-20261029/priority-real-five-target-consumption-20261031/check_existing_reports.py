"""Preflight real registered report consumption; no numerical execution/admission.

Exercise the already frozen consumer's target-family branch with real reports
from both producers. Separately call the unchanged five-report and cross-scope
predicates. This cannot replace the full45 terminal collector or full46 join.
"""
from pathlib import Path
import copy
import datetime
import hashlib
import importlib.util
import json
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
PRIORITY = PLAN / 'priority-source-aware-transition'
ACTUAL = PRIORITY / 'actual-consumer-cross0056-gpu-visible-20261030'
OPTIMIZED = PLAN / 'teacher3407-3090-optimized-restart-20261029'


def ref(path):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents))
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def reject(call, label):
    try:
        call()
    except (ValueError, AssertionError):
        return label
    raise AssertionError('unexpected admission: ' + label)


def main():
    assert not sys.flags.optimize
    preparation = ACTUAL / 'candidate-preparation.json'
    assert ref(preparation)['sha256'] == 'e0e9b592160febeb6c224773db5c83293325b3faad8231be18049ef89cc238b1'
    ready = json.loads(preparation.read_bytes())
    for name in ('mixed_admission.py', 'source-pins.json'):
        read(ready['source_files'][name]) if name.endswith('.json') else ref_check(ready['source_files'][name])
    sys.path.insert(0, str(ACTUAL))
    import mixed_admission as consumer
    pins, pins_sha = consumer.load_pins()
    assert pins_sha == ready['source_files']['source-pins.json']['sha256']
    status_dir = PLAN / 'status-request-20261031T180411'
    status = read(read(ref(status_dir / 'complete-status-and-plan-readback.json'))['current_status'])
    audit_pin = next(x for x in status['evidence'] if x['path'].endswith('unchanged-original30-partial-source-check.json'))
    audit = read(audit_pin)
    assert audit['checked_subset']['sequences'] == ['0010', '0016', '0018', '0022', '0023']
    assert audit['full_remaining45_collector_still_required'] and audit['full46_six_scope_join_still_required']
    assert not audit['scientific_acceptance']
    targets = []
    for item in audit['records']:
        for pin in item['quartet'].values():
            ref_check(pin)
        targets.append(dict(item['quartet']['independent-targets'], sequence_id=item['sequence_id'], protocol='3090_jumps_once'))

    source_by_name = dict(jumps_manifest=OPTIMIZED / 'entry/candidate-input-manifest.json',
                          jumps_driver=OPTIMIZED / 'entry/run_mixed_teacher_numeric.py',
                          jumps_joiner=OPTIMIZED / 'entry/join_mixed_teacher_numeric.py')
    roots = {name: ref(path) for name, path in source_by_name.items()}
    assert {name: pin['sha256'] for name, pin in roots.items()} == pins['jumps_roots']
    source_refs = [*roots.values(), pins['sources']['portable_reader']]
    source_refs += [{k: r[k] for k in ('path', 'bytes', 'sha256')} for r in targets]
    output = HERE / 'real-five-target-evidence-only-v2'
    assert not output.exists()
    output.mkdir()
    mappings = []
    for i, pin in enumerate(source_refs):
        ref_check(pin)
        # The real consumer imports its pinned reader via importlib. Preserve
        # the Python suffix; all contents and source identities remain exact.
        suffix = '.py' if Path(pin['path']).suffix == '.py' else '.dat'
        relative = '%03d%s' % (i, suffix)
        shutil.copyfile(pin['path'], output / relative)
        actual = ref(output / relative)
        assert (actual['bytes'], actual['sha256']) == (pin['bytes'], pin['sha256'])
        mappings.append(dict(source_path=pin['path'], relative_path=relative, bytes=pin['bytes'], sha256=pin['sha256']))
    catalog = dict(kind='teacher3407_portable_preserved_evidence_catalog_v1', roots=roots, files=mappings,
                   expected_factor_rows=audit['checked_subset']['common_factor_reference']['per_sequence_rows'])
    save(output / 'catalog.json', catalog)
    catalog_ref = ref(output / 'catalog.json')
    reader = consumer.load_reader(pins, output, catalog_ref['sha256'])
    evidence = reader.Evidence(output, catalog_ref['sha256'])
    opened = []
    original_open = Path.open

    def guarded(path, *args, **kwargs):
        assert path.is_relative_to(output), 'unmapped original absolute path read: ' + str(path)
        opened.append(str(path))
        return original_open(path, *args, **kwargs)

    with patch.object(Path, 'open', guarded):
        checked, loop_sha = consumer.target_family(reader, evidence, '3090_jumps_once', targets, pins)
        evidence.recheck()
    assert checked['sequences'] == audit['checked_subset']['sequences']
    assert checked['labels'] == audit['checked_subset']['labels'] == 644579
    assert checked['reference'] == audit['checked_subset']['common_factor_reference']

    original_path = PRIORITY / 'join_original_six_scope_reports.py'
    assert ref(original_path)['sha256'] == '7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
    sys.path.insert(0, str(PRIORITY))
    import join_original_six_scope_reports as original
    source_aware = PLAN / 'full46-source-aware-five-scope-completion-20261030/source_aware_five_reports.py'
    assert ref(source_aware)['sha256'] == '61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871'
    spec = importlib.util.spec_from_file_location('actual_source_aware_five', source_aware)
    five_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(five_module)
    five_index = source_aware.parent / 'summary-schema-v2/full46-source-aware-five-scope-report-index.json'
    assert ref(five_index)['sha256'] == 'eb255089f06c0ca752b37ed20eb3f6f888b9ec8dab43a102e2915d4ef2f0612b'
    five = json.loads(five_index.read_bytes())['reports']
    base, data, original_pins, reference, _ = original.load_contract()
    by_id = {r['sequence_id']: r for r in five}
    results = []
    for record in targets:
        sid = record['sequence_id']
        context = original.sequence_context(base, data, reference, sid)
        receipt, values, five_refs, protocol = five_module.five_report_values(by_id[sid], context, original)
        report = evidence.json(record)
        original.cross_scope(report, values, context, reference)
        results.append(dict(sequence_id=sid, source_task=context['sequence']['source_task'],
                            database_sha256=context['sequence']['database']['sha256'],
                            target_record=record, five_scope_receipt=by_id[sid]['receipt'],
                            original_five_reports=five_refs, five_evidence_protocol=protocol,
                            existing_report_values_and_cross_scope_predicates_passed=True))
    assert {r['source_task'] for r in results} == set(consumer.PRODUCERS)
    boundaries = []
    boundaries.append(reject(lambda: consumer.verify_bundle(output, catalog_ref['sha256'], '0'*64),
                             'partial_real_reports_cannot_admit_full46_consumer'))
    changed = dict(targets[0], sha256='0'*64)
    boundaries.append(reject(lambda: evidence.json(changed), 'report_reference_SHA_tamper_rejected'))
    bridge_path = OPTIMIZED / 'join_optimized_targets_source_aware_five_scopes_v2.py'
    assert ref(bridge_path)['sha256'] == '272b0b616c0f1772b70d66fc856585a7af3d92efe272be966461e5cd07773b11'
    spec = importlib.util.spec_from_file_location('original_full46_bridge', bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    boundaries.append(reject(lambda: bridge.full_coverage(five, targets, sorted(by_id)),
                             'original_full46_bridge_rejects_partial_targets'))
    evidence.recheck()
    proof = dict(kind='real_partial_target_consumer_and_cross_scope_preflight_v1',
                 at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__),
                 consumer_preparation=ref(preparation), actual_consumer=ready['source_files']['mixed_admission.py'],
                 source_pins=ready['source_files']['source-pins.json'], original_six_helper=ref(original_path),
                 original_five_reader=ref(source_aware), full46_bridge=ref(bridge_path),
                 registered_report_audit=audit_pin, full_five_index=ref(five_index),
                 catalog=catalog_ref, copied_files=len(mappings), copied_bytes=sum(x['bytes'] for x in mappings),
                 actual_consumer_original30_target_loop_SHA=loop_sha,
                 mapped_consumption_opens=len(opened), all_target_family_reads_below_bundle=True,
                 checked_sequences=checked['sequences'], labels=checked['labels'], records=results,
                 boundary_checks=boundaries, raw_reports_rewritten=False,
                 numerical_oracle_or_model_executed=False, new_numeric_acceptance=False,
                 full45_terminal_collection_replaced=False, complete46_six_scope_accepted=False,
                 priority_training_admitted=False, Linux_runtime_admitted=False,
                 remote_calls=0, live_task_changes=0, full_A_K_complete=False)
    save(HERE / 'complete-real-report-consumption-preflight.json', proof)
    print(json.dumps({k: proof[k] for k in ('checked_sequences','labels','copied_files','copied_bytes',
                                          'mapped_consumption_opens','complete46_six_scope_accepted')}))


def ref_check(pin):
    assert ref(pin['path']) == pin


if __name__ == '__main__':
    main()
