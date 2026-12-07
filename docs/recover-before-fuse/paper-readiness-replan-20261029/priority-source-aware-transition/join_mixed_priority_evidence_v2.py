"""Bind unchanged serialized groups to actual mixed-producer numerical evidence.

This is a separately versioned prerequisite, not a legacy training manifest.
It neither substitutes executed source identities nor admits model execution.
Complete mode requires all 46 original sequences. Pilot mode is fixed to the
already completed 0087 and cannot be used by a training consumer.
"""
from pathlib import Path
from collections import Counter
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PINS = {
    'source-pins.json': 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa',
    'consumer-interface-audit-20261029.json': 'f3db0c83d808c2631c7260a8b88d523e48b1e382cdf9625e87ac2533af617c83',
    'mixed-consumer-source-role-preparation-20261029/actual-source-roles-and-original-gates.json': '94f31a2ecd83686e976411a1db29c8b775bafafe73615cdf2a1769602fc93569',
    'prepare_source_bound_priority_index.py': '85698a6e7dc88bc21897840b0a89bfbf319f1feec1e8ab1022469e9b61eac676',
    'join_original_six_scope_reports.py': '7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75',
    'run_original_five_scopes_once.py': '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377',
    'run_remaining_five_scope_sequence_once.py': 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26',
}
PREREQUISITE = BASE/'artifacts/rbf-final-teacher-main-prerequisite-seed3407-20261006/final-main-prerequisite.json'
PREREQUISITE_SHA = 'ca599a35328c4771a470ceb1b0f43eee82906c31135987e37df256263d236aa6'
PILOT_JOIN = HERE/'original-six-scope-join-preparation-20261029/actual0087-source-join/original-six-scope-join.json'
PILOT_SHA = '87ad86041278cdded5a1facb9d0de14952e48d0bc271b78ad60768a2c6947781'
MAIN_FLAGS = (
    'strict_declared_support_partition_coverage', 'padded_float64_mass_arithmetic_verified',
    'output_class_recovery_provenance_verified', 'all_raw_factor_and_causal_commits_verified',
    'all_decisions_search_or_capacity_undecided_semantics_verified',
    'all_203_feature_recipe_values_independently_verified',
    'all_scorer_contexts_bound_to_original_causal_raw_history',
)


def require(value, message):
    if not value:
        raise ValueError(message)


def ordinary(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink input/output forbidden')
    return path


def ref(path):
    path = ordinary(path)
    size, digest = 0, hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            size += len(block)
            digest.update(block)
    require(path.stat().st_size == size, 'file size changed while reading')
    return dict(path=str(path), bytes=size, sha256=digest.hexdigest())


def read_ref(record):
    require(ref(record['path']) == record, 'evidence bytes or size changed')
    return json.loads(Path(record['path']).read_bytes())


def save(path, value):
    with ordinary(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_main(m, b, pre, data, audit):
    """Preserve the original main-model, byte, capacity and tolerance predicates."""
    plan = data['published_plan']
    lineage = audit['reusable_main_lineage']
    require(m['kind'] == 'rbf_final_refit_full_exclusive_cohort_independent_structure_causal_mass_recovery_state_action_scope_acceptance_v1', 'main kind')
    require(b['kind'] == 'rbf_final_refit_full_train_forest_independent_bytes_events_factor_admission_v1', 'main bytes kind')
    require(m['driver_freeze_sha256'] == 'f36f644f5f18fad3e5ab489edbc949e93bcab4efce22749dcb90211c8c8b27f7', 'main numerical source')
    require(m['seed'] == b['seed'] == pre['seed'] == plan['seed'] == 3407, 'main seed')
    require(m['task_id'] == b['task_id'] == pre['main_task_id'] and m['recipe_sha256'] == b['recipe_sha256'], 'main task identity')
    require(m['byte_admission_sha256'] == plan['final_main_byte_admission_sha256'] == pre['byte_admission_sha256'] == lineage['byte']['sha256'], 'main byte binding')
    require(plan['final_main_acceptance_sha256'] == pre['main_acceptance_sha256'] == lineage['main']['sha256'], 'main acceptance binding')
    require(m['final_model_sha256'] == b['final_model_sha256'] == pre['final_model_sha256'] == plan['final_refit_model_sha256'], 'final model')
    require(m['checkpoint_sha256'] == b['final_checkpoint_sha256'] == plan['checkpoint']['sha256'], 'final checkpoint')
    require(m['original_model_sha256'] != m['final_model_sha256'] and m['old_model_full_forest_acceptance_inherited'] is False, 'legacy acceptance inheritance')
    require(m['completed_sequences'] == 46 and m['completed_events'] == 7445 and m['rows'] == 223355, 'main full coverage')
    require(b['method'] == 'rbf' and all(m[k] is True for k in MAIN_FLAGS), 'main semantic scope')
    require(b['all_registered_bytes_verified'] is True and b['all_46_sequences_7445_events_and_final_model_factor_nodes_verified'] is True, 'main full bytes/factors')
    ids = [r['sequence_id'] for r in b['sequences']]
    require(len(ids) == len(set(ids)) == 46 and set(ids) == {r['sequence_id'] for r in data['rows']}, 'main sequence identities')
    require(sum(r['events'] for r in b['sequences']) == 7445, 'main event count')
    require(m['atol'] == m['rtol'] == 1e-8, 'main original tolerance')
    count = m['capacity_undecided_component_decisions']
    require(type(count) is int and count >= 0, 'main capacity count')
    require(m['conditional_full_legal_action_search_and_declared_gap_verified'] is (count == 0), 'capacity is not optimum')
    require(m['full_model_posterior_optimum_regret_independently_computed'] is False, 'model bound is not identity optimum')
    require(pre['kind'] == 'rbf_final_refit_main_prerequisite_for_capacity_teacher_v1' and pre['main_prerequisite_verified'] is True, 'main prerequisite')
    require(pre['teacher_runtime_or_targets_admitted'] is False and len(pre['sequence_proof_sha256']) == 46, 'main prerequisite scope')
    require(plan['final_main_prerequisite_artifact']['sha256'] == PREREQUISITE_SHA, 'registered main prerequisite')


def load_context():
    require(not sys.flags.optimize, 'assertion-preserving interpreter required')
    snapshots = {name: ref(HERE/name) for name in PINS}
    require(all(r['sha256'] == PINS[n] for n, r in snapshots.items()), 'prepared entry/source pin changed')
    index = module('source_bound_priority_index', HERE/'prepare_source_bound_priority_index.py')
    six = module('source_bound_six_join', HERE/'join_original_six_scope_reports.py')
    pins, paths, data, sealed, readiness, binder, binder_ast = index.load_sources()
    base, six_data, _, factor_reference, target_join = six.load_contract()
    require(data == six_data, 'two evidence joins use different production inputs')
    roles = read_ref(snapshots['mixed-consumer-source-role-preparation-20261029/actual-source-roles-and-original-gates.json'])
    audit = read_ref(snapshots['consumer-interface-audit-20261029.json'])
    require(roles['input_manifest'] == pins['inputs']['manifest'], 'source roles input manifest')
    maps = data['source_bindings']['expected_runtime_sources_by_producer']
    actual = roles['actual_runtime_source_files']
    require(set(actual) == set(maps), 'actual producer source set')
    for task, files in actual.items():
        require(set(files) == set(maps[task]) and len(files) == 130, 'complete actual producer source map')
        for name, record in files.items():
            require(ref(record['path']) == record and record['sha256'] == maps[task][name], 'actual producer source bytes')
    assignments = {r['sequence_id']: r['source_task'] for r in data['rows']}
    require(assignments == roles['producer_sequence_assignments'], 'actual producer sequence assignments')
    require(dict(Counter(assignments.values())) == pins['expected']['production_source_counts'], '11/35 source split')
    for record in roles['exact_shared_feature_modules']:
        require(ref(record['path']) == record, 'shared feature source changed')
    require(ref(audit['frozen_trainer']['path']) == audit['frozen_trainer'], 'original trainer changed')
    lineage = audit['reusable_main_lineage']
    m, b = read_ref(lineage['main']), read_ref(lineage['byte'])
    pre_ref = ref(PREREQUISITE)
    require(pre_ref['sha256'] == PREREQUISITE_SHA, 'main prerequisite bytes')
    pre = read_ref(pre_ref)
    validate_main(m, b, pre, data, audit)
    return dict(six=six, target_join=target_join, base=base, data=data, pins=pins,
                sealed=sealed, readiness=readiness, binder=binder, binder_ast=binder_ast,
                factor_reference=factor_reference, roles=roles, audit=audit,
                snapshots=snapshots, main=m, byte=b, prerequisite=pre, prerequisite_ref=pre_ref)


def require_coverage(proof, data, complete):
    require(proof['kind'] == 'teacher3407_original_six_scope_same_database_join_v1', 'six-scope evidence kind')
    require(proof['entry']['sha256'] == PINS['join_original_six_scope_reports.py'], 'six-scope join source')
    expected = sorted(r['sequence_id'] for r in data['rows']) if complete else ['0087']
    ids = [r['sequence_id'] for r in proof['sequences']]
    require(len(ids) == len(set(ids)) == len(expected) and sorted(ids) == expected, 'exact complete46 or explicit0087 coverage required')
    require(proof['sequence_count'] == len(expected), 'sequence count')
    require(proof['all_six_scopes_complete_for_reported_sequences'] is True, 'all six numerical scopes required')
    require(proof['complete46_six_scope_numeric_coverage'] is complete, 'pilot cannot admit full46')
    require(proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and proof['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'original tolerances')
    require(proof['original_report_headers_rewritten'] is False and proof['numerical_oracle_reexecuted'] is False, 'unchanged actual numerical evidence')
    require(proof['priority_training_admitted'] is False and proof['full_teacher_scientific_acceptance'] is False, 'no inherited training/scientific acceptance')
    totals = {k: sum(r[k] for r in proof['sequences']) for k in ('events', 'labels', 'factors')}
    require(proof['totals'] == totals, 'six-scope totals')
    if complete:
        require(totals == dict(events=7445, labels=5560061, factors=223355), 'full numerical scope totals')


def bind_group(row, target, joined, original_row):
    sid = original_row['sequence_id']
    db = next(r for r in original_row['storage']['members'] if r['path'].endswith('.sqlite'))
    require(row['sequence_id'] == target['sequence_id'] == joined['sequence_id'] == sid, 'group/target sequence')
    require(row['source_task'] == target['source_task'] == joined['source_task'] == original_row['source_task'], 'group/target actual producer')
    require(row['archive_sha256'] == target['archive_sha256'] == joined['archive_sha256'] == original_row['archive_sha256'], 'group/target exact archive')
    require(target['database_sha256'] == joined['database_sha256'] == db['sha256'], 'group/target database')
    require(row['events'] == target['events'] == joined['events'] == original_row['serialized_counts']['events'], 'group/target events')
    require(row['groups'] == original_row['serialized_counts']['groups'], 'complete serialized groups')
    require(row['labels'] == target['numeric']['labels'] == target['trajectory']['labels'] == joined['labels'] == original_row['serialized_counts']['labels'], 'group/target labels')
    require(joined['factors'] == target['original_factors']['rows'], 'factor rows')
    require(joined['six_scopes_numerically_joined_for_this_exact_database'] is True, 'exact database all six checks')
    require(row['priority_training_admitted'] is False, 'source serialization is not training admission')


def require_target_protocols(targets, complete):
    expected = {'restored112_payload_cache': 1, 'a100_payload_cache': 45} if complete else {'restored112_payload_cache': 1}
    require(dict(Counter(r['protocol'] for r in targets)) == expected, 'exact actual verifier source coverage')
    require(len({r['sequence_id'] for r in targets}) == len(targets), 'unique actual target identities')
    require([r['sequence_id'] for r in targets if r['protocol']=='restored112_payload_cache'] == ['0087'], '0087 original verifier source retained')


def run(context, proof_ref, output, complete):
    started, cpu_started = time.monotonic(), time.process_time()
    proof = read_ref(proof_ref)
    require_coverage(proof, context['data'], complete)
    if not complete:
        require(proof_ref == ref(PILOT_JOIN) and proof_ref['sha256'] == PILOT_SHA, 'pilot restricted to existing0087')
    output = ordinary(output)
    require(output.is_relative_to(BASE) and not output.exists() and output.parent.is_dir(), 'new external output directory required')
    five_index = read_ref(proof['five_index'])['reports']
    by_five = {r['sequence_id']: r for r in five_index}
    require(len(by_five) == len(five_index) == len(proof['sequences']), 'five-index identities')
    targets = [r['target_record'] for r in proof['sequences']]
    require_target_protocols(targets, complete)
    if complete:
        target_records = read_ref(proof['target_index'])['reports']
        require({r['sequence_id']:r for r in targets} == {r['sequence_id']:r for r in target_records} and len(target_records) == 46, 'actual target index binding')
    output.mkdir()
    # Execute each original per-report assertion loop as a metadata check in
    # its own interpreter. No numerical oracle, model, database replay or RPC.
    source_checks = []
    six, target_join = context['six'], context['target_join']
    joiner = context['pins']['inputs']['joiner']
    for protocol, source in [('restored112_payload_cache', target_join.CANDIDATE), ('a100_payload_cache', target_join.A100_CANDIDATE)]:
        records = [r for r in targets if r['protocol'] == protocol]
        if not records:
            continue
        record_path, check_path = output/(protocol+'-records.json'), output/(protocol+'-source-check.json')
        save(record_path, records)
        subprocess.run([sys.executable, joiner['path'], '--worker', protocol, '--source', str(source),
                        '--records', str(record_path), '--worker-output', str(check_path)], check=True)
        checked = read_ref(ref(check_path))
        require(checked['all_original_per_report_assertions_preserved'] == 30, 'original target assertions')
        require(checked['subset']['sequences'] == sorted(r['sequence_id'] for r in records), 'source-group report coverage')
        source_checks.append(ref(check_path))
    require(sum(json.loads(Path(r['path']).read_bytes())['subset'] is not None for r in source_checks) == (2 if complete else 1), 'source-specific verification groups')
    data = context['data']
    sealed = {r['sequence']:r for r in context['sealed']['sequences']}
    rows = {r['sequence_id']:r for r in data['rows']}
    results = []
    for joined in proof['sequences']:
        sid = joined['sequence_id']
        sc = six.sequence_context(context['base'], data, context['factor_reference'], sid)
        require(by_five[sid]['receipt'] == joined['five_scope_receipt'], 'five-scope receipt binding')
        _, values, completed = six.five_reports(by_five[sid], sc)
        require({n:completed['stages'][n]['report'] for n in six.original.ORDER} == joined['original_five_reports'], 'five original reports')
        target = target_join.transport_receipt(joined['target_record'])
        six.cross_scope(target, values, sc, context['factor_reference'])
        saved = sealed[sid]
        serial_ref = ref(saved['serialization_receipt'])
        require(serial_ref['sha256'] == saved['serialization_receipt_sha256'] == data['collected_metadata_snapshots'][serial_ref['path']], 'serialized receipt identity')
        serial = read_ref(serial_ref)
        groups_ref = ref(Path(serial_ref['path']).parent/'groups.jsonl')
        row = context['binder'](rows[sid], saved, serial, Path(groups_ref['path']), groups_ref['sha256'])
        bind_group(row, target, joined, rows[sid])
        results.append(dict(row, groups=groups_ref, group_count=row['groups'],
            serialization_receipt=serial_ref, five_scope_receipt=joined['five_scope_receipt'],
            actual_target_record=joined['target_record'], factors=joined['factors'],
            database_sha256=joined['database_sha256']))
    require(ref(proof_ref['path']) == proof_ref, 'six evidence changed during join')
    for name, record in context['snapshots'].items():
        require(ref(record['path']) == record, 'source changed during join: '+name)
    # Recheck producer and main-source identities after the evidence join.
    for files in context['roles']['actual_runtime_source_files'].values():
        for record in files.values():
            require(ref(record['path']) == record, 'producer source changed during join')
    for key in ('main', 'byte'):
        read_ref(context['audit']['reusable_main_lineage'][key])
    read_ref(context['prerequisite_ref'])
    totals = dict(sequences=len(results), events=sum(r['events'] for r in results),
        groups=sum(r['group_count'] for r in results), labels=sum(r['labels'] for r in results),
        factor_rows=sum(r['factors'] for r in results))
    if complete:
        require(totals == {k:v for k,v in context['pins']['expected'].items() if k!='production_source_counts'}, 'complete cohort totals')
    result = dict(kind='mixed_teacher_preserved_groups_six_scope_evidence_prerequisite_v2',
        at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__),
        source_pins=context['snapshots']['source-pins.json'], actual_source_roles=context['snapshots']['mixed-consumer-source-role-preparation-20261029/actual-source-roles-and-original-gates.json'],
        original_consumer_audit=context['snapshots']['consumer-interface-audit-20261029.json'],
        main_lineage=context['audit']['reusable_main_lineage'], main_prerequisite=context['prerequisite_ref'],
        six_scope_evidence=proof_ref, original_target_source_checks=source_checks,
        actual_producer_sources=data['source_bindings']['expected_runtime_sources_by_producer'],
        actual_verifier_source_counts=dict(Counter(r['protocol'] for r in targets)),
        sequences=results, totals=totals,
        cohort_fit_sequences=context['readiness']['fit_sequences'], cohort_holdout_sequences=context['readiness']['holdout_sequences'],
        semantic_ATOL_RTOL=[1e-8,1e-8], factor_ATOL_RTOL=[1e-4,1e-4],
        complete46_input_evidence_joined=complete, pilot_only=not complete,
        all_reported_group_bytes_rehashed=True, source_only_or_partial_report_used_as_numeric_evidence=False,
        model_or_numerical_oracle_executed=False, groups_reexported=False, legacy_receipts_fabricated=False,
        report_headers_rewritten=False, combined_executed_source_map_created=False,
        training_manifest_created=False, priority_training_admitted=False, full_A_K_complete=False,
        all_original48_consumer_conditions_executed=False,
        remaining=['Integrate the separate compact/mixed consumer boundary with every original applicability condition; preserve legacy rejection.',
                   'Complete full46 input evidence before any trainable manifest.',
                   'Frozen Linux and explicit publication/execution authorization; no authorization is conferred by this receipt.',
                   'Ten-epoch original training, earliest minimum holdout selection, independent checkpoint/ranking/runtime acceptance.'],
        wall_seconds=time.monotonic()-started, CPU_seconds=time.process_time()-cpu_started,
        formal_resource_comparison=False, remote_task_mutations=0)
    save(output/'mixed-input-evidence-prerequisite.json', result)
    print(json.dumps(dict(report=ref(output/'mixed-input-evidence-prerequisite.json'), totals=totals,
        complete46_input_evidence_joined=complete, priority_training_admitted=False)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot0087', action='store_true')
    mode.add_argument('--complete46', action='store_true')
    parser.add_argument('--six-scope-join', type=Path)
    parser.add_argument('--six-scope-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    context = load_context()
    if args.pilot0087:
        require(args.six_scope_join is None and args.six_scope_sha256 is None, 'pilot input is fixed')
        proof = ref(PILOT_JOIN)
    else:
        require(args.six_scope_join and args.six_scope_sha256, 'complete evidence reference required')
        proof = ref(args.six_scope_join)
        require(proof['sha256'] == args.six_scope_sha256, 'complete evidence SHA')
    run(context, proof, args.output, bool(args.complete46))


if __name__ == '__main__':
    main()
