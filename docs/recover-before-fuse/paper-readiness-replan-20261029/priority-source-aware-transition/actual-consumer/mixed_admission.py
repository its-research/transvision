"""Actual mixed-producer priority input gate. No model, RPC, or oracle runs.

The old single-producer gate remains unchanged and rejects this input. Its 48
conditions are explicitly mapped here to their real per-producer/per-sequence
evidence. No legacy acceptance receipt or combined executed-source map is made.
"""
from pathlib import Path, PurePosixPath
from collections import Counter
from types import SimpleNamespace
import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BACKEND = 'exclusive_root_partition_regions_v1'
REQUEST_KIND = 'mixed_teacher_priority_consumer_request_v1'
MANIFEST_KIND = 'exclusive_component_priority_counterfactual_train_v1'
PRODUCERS = {'75f081a82a3a4d4eb115437c2e27e69c': 11,
             '832a23d19dec4ddab3aa07963e5f6b27': 35}
TRAINING_ONLY = {'transvision/models/event_track_v2x/exclusive_allocation_training.py',
                 'transvision/models/event_track_v2x/exclusive_priority_admission.py'}
TOL = [1e-8, 1e-8]
FTOL = [1e-4, 1e-4]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def ordinary(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink forbidden')
    return path


def read_ref(record):
    p = ordinary(record['path']); raw = p.read_bytes()
    require(len(raw) == record['bytes'] and sha(raw) == record['sha256'], 'source pin differs: ' + str(p))
    return raw


def load_pins():
    raw = (HERE/'source-pins.json').read_bytes()
    pins = json.loads(raw)
    require(pins['kind'] == 'mixed_priority_actual_consumer_source_pins_v1', 'source pins kind')
    return pins, sha(raw)


def load_reader(pins, bundle=None, catalog_sha=None):
    r = pins['sources']['portable_reader']
    path=Path(r['path'])
    if bundle is not None:
        raw=ordinary(Path(bundle)/'catalog.json').read_bytes()
        require(sha(raw)==catalog_sha,'catalog SHA before reader load')
        catalog=json.loads(raw)
        matches=[x for x in catalog['files'] if x['source_path']==r['path']]
        require(len(matches)==1,'catalog must include frozen portable reader source')
        item=matches[0];rel=PurePosixPath(item['relative_path'])
        require(not rel.is_absolute() and '..' not in rel.parts and item['sha256']==r['sha256'] and item['bytes']==r['bytes'],'reader mapped source identity')
        path=ordinary(Path(bundle)/str(rel))
        require(sha(path.read_bytes())==r['sha256'] and path.stat().st_size==r['bytes'],'reader bytes')
    else:
        read_ref(r)
    spec = importlib.util.spec_from_file_location('_explicit_original_evidence_reader', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def complete_records(request, expected_ids):
    require(request['kind'] == REQUEST_KIND, 'actual consumer request required')
    require(request['fixture'] is False and request['dataset'] == 'spd' and request['split'] == 'train', 'real SPD train only')
    require(request['seed'] == 3407 and type(request['seed']) is int, 'this version binds seed3407')
    require(request['semantic_ATOL_RTOL'] == TOL and request['factor_ATOL_RTOL'] == FTOL, 'original tolerances')
    rows = request['sequences']; ids = [r['sequence_id'] for r in rows]
    require(len(rows) == len(set(ids)) == 46 and ids == expected_ids, 'complete original46 ordered sequences required')
    require(dict(Counter(r['source_task'] for r in rows)) == PRODUCERS, 'real11+35 producer coverage')
    require(sum(r['events'] for r in rows) == 7445 and sum(r['labels'] for r in rows) == 5560061
            and sum(r['factors'] for r in rows) == 223355 and sum(r['group_count'] for r in rows) == 1004381, 'complete original totals')
    for row in rows:
        for key in ('actual_target_record', 'five_scope_receipt', 'original_five_reports',
                    'groups', 'serialization_receipt', 'production_plan'):
            require(key in row, 'missing complete evidence: ' + key)
    protocols = dict(Counter(r['actual_target_record']['protocol'] for r in rows))
    require(protocols in ({'restored112_payload_cache': 1, 'a100_payload_cache': 45},
                          {'restored112_payload_cache': 1, '3090_jumps_once': 45}), 'exact supported verifier sources')
    require([r['sequence_id'] for r in rows if r['actual_target_record']['protocol'] == 'restored112_payload_cache'] == ['0087'], 'original0087 source identity')
    return rows


def target_family(reader, e, protocol, records, pins):
    if protocol != '3090_jumps_once':
        return reader.target_predicate(e, protocol, records)
    roots = pins['jumps_roots']
    for name, expected in roots.items():
        require(e.catalog['roots'][name]['sha256'] == expected, 'jumps source identity: ' + name)
    data = e.named('jumps_manifest'); driver = e.named('jumps_driver', False)
    constants = ('ENTRY_SHA', 'ORIGINAL_ENTRY_SHA', 'ORIGINAL_MANIFEST_SHA', 'READER_SHA', 'JUMPS_SHA', 'JUMPS_SCOPE_SHA')
    driver_ns, _ = reader.predicates(driver, [], constants, dict(OLD=data['old_source_task'], NEW=data['collection_task']))
    raw = e.named('jumps_joiner', False)
    helpers, _ = reader.predicates(raw, ['canonical', 'finite_nonnegative', 'validate_optimization_report'],
        ('PINS', 'FACTOR_ENTRY_SHA'), dict(json=json, math=math, **{k:v for k,v in vars(driver_ns).items() if k != '__builtins__'}))
    original = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'join')
    at = next(i for i,n in enumerate(original.body) if isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == 'reports')
    loop = original.body[at]
    require(sum(isinstance(n, ast.Assert) for n in ast.walk(loop)) == 30, 'original30 target predicates')
    derived = copy.deepcopy(original); derived.body = derived.body[:at+1]
    derived.body[0] = ast.parse('assert len(data["rows"]) == 46 and 0 < len(reports) <= 45').body[0]
    derived.body += ast.parse('return {"sequences": sorted(seen), "labels": labels, "reference": reference}').body
    require(ast.dump(loop, include_attributes=False) == ast.dump(derived.body[at], include_attributes=False), 'target predicates altered')
    ns = {k:v for k,v in vars(helpers).items() if k != '__builtins__'}
    ns.update(hashlib=hashlib, EXPECTED_FACTOR_ROWS=e.catalog['expected_factor_rows'])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[])), '<actual-jumps-source-loop>', 'exec', optimize=0), ns)
    return ns['join']([e.json(r) for r in records], data, roots['jumps_manifest']), sha(ast.dump(loop, include_attributes=False).encode())


def target_transport(reader, e, record, pins, expected):
    if record['protocol'] != '3090_jumps_once':
        return reader.transport_evidence(e, record)
    binding = e.named('optimized_execution_binding')
    require(binding['kind'] == 'teacher3407_3090_jumps_once_execution_binding_v1', 'actual optimized execution binding')
    require(binding['manifest_sha256'] == pins['jumps_roots']['jumps_manifest']
            and binding['input_package_sha256'] == pins['jumps_input_package_sha256'], 'optimized original input')
    require(binding['parallel_sequences'] == 8 and binding['CUDA_disabled'] is True, 'optimized execution contract')
    require(binding['task_source_sha256'] == pins['optimized_bootstrap_sha256']
            and binding['source_overlay_sha256'] == pins['optimized_overlay_sha256'], 'optimized executed source')
    submission = e.json(dict(path=binding['submission_path'], sha256=binding['submission_sha256']))
    require(submission['task_id'] == binding['task_id'] and submission['source_sha256'] == binding['task_source_sha256']
            and submission['overlay_sha256'] == binding['source_overlay_sha256']
            and submission['manifest_sha256'] == binding['manifest_sha256'], 'optimized actual submission')
    require(isinstance(binding['task_id'], str) and len(binding['task_id']) == 32, 'actual task id required')
    receipt = e.json(dict(path=record['collection_receipt_path'], sha256=record['collection_receipt_sha256']))
    raw = e.raw(pins['sources']['optimized_join'])
    pure, _ = reader.predicates(raw, ['validate_optimized_receipt'],
        ('MANIFEST', 'PILOT_REPORT'), dict())
    pure.validate_optimized_receipt(receipt, binding, expected)
    item = receipt['downloaded_artifacts']['independent-targets-'+record['sequence_id']]
    require(item['path'] == record['path'] and item['sha256'] == record['sha256'], 'actual target registered artifact')
    e.raw(item)
    run = e.json(receipt['downloaded_artifacts']['execution-'+record['sequence_id']])
    require(run['sequence'] == record['sequence_id'] and run['failure'] is None, 'actual sequence successful exit')
    return e.json(record)


def contract48(audit, context):
    """48 explicitly enumerated semantic mappings; no fabricated legacy t/c."""
    c = context; p = c['plan']; m = c['main']; b = c['byte']; pre = c['prerequisite']
    plans = c['plans']; reports = c['reports']; sources = c['producer_sources']; training = c['consumer_sources']
    binding = c['binding']; config = p['configuration']; seed = p['seed']; model = p['final_refit_model_sha256']
    checks = [
        TRAINING_ONLY <= set(training),
        all(not TRAINING_ONLY.intersection(x) for x in sources.values()),
        c['actual_producer_sources_verified'] and c['shared_feature_sources_verified'],
        type(seed) is int and seed == 3407,
        c['main_kinds_verified'] and c['all_actual_target_kinds_verified'],
        c['main_driver_verified'] and c['target_driver_chain_verified'],
        c['frozen_numeric_operator_chain_verified'],
        m['seed'] == b['seed'] == seed and all(x['model_binding']['seed'] == seed for x in plans),
        m['task_id'] == b['task_id'] and m['recipe_sha256'] == b['recipe_sha256'],
        m['byte_admission_sha256'] == c['byte_sha256'] and b['method'] == 'rbf',
        m['completed_sequences'] == 46 and m['completed_events'] == 7445,
        m['final_model_sha256'] == b['final_model_sha256'] == model and all(x['model_binding']['model_sha256'] == model for x in plans),
        m['original_model_sha256'] != model and m['old_model_full_forest_acceptance_inherited'] is False,
        m['checkpoint_sha256'] == b['final_checkpoint_sha256'] == p['checkpoint']['sha256'] and all(x['model_binding']['checkpoint_sha256'] == p['checkpoint']['sha256'] for x in plans),
        b['all_registered_bytes_verified'] is True and b['all_46_sequences_7445_events_and_final_model_factor_nodes_verified'] is True,
        len(b['sequences']) == len({r['sequence_id'] for r in b['sequences']}) == 46 and sum(r['events'] for r in b['sequences']) == 7445,
        c['all46_same_database_six_scopes_verified'] and sum(x['expected_events'] for x in plans) == 7445,
        all(x['protocol']['dataset'] == x['model_binding']['dataset'] == 'spd' and x['protocol']['split'] == x['model_binding']['fit_split'] == 'train' for x in plans),
        all(x['fixture'] is False for x in plans),
        all(x['configuration'] == config for x in plans),
        config['method'] == 'rbf' and config['allocation'] == 'teacher' and config['backend'] == BACKEND and config['limits']['residual_partition_version'] == 1 and config['state']['candidate_protocol'] == 'rbf-all-class-top64-v1',
        all(x['source_sha256'] == sources[r['source_task']] for x,r in zip(plans,reports)),
        c['production_receipt_and_member_SHA_verified'],
        m['byte_admission_sha256'] == p['final_main_byte_admission_sha256'] and p['final_main_acceptance_sha256'] == c['main_sha256'],
        p['final_main_byte_admission_sha256'] == c['byte_sha256'],
        c['production_task_and_artifact_identity_verified'],
        all(r['native_streams']['native_plan_sha256'] == ref['sha256'] for r,ref in zip(reports,c['production_plan_refs']))
        and all(r['submitted_plan_sha256'] == c['verifier_assembly_plan_sha256_by_protocol'][record['protocol']]
                for r,record in zip(reports,c['target_records'])) and c['actual_sequence_plan_bytes_verified'],
        c['registered_archives_and_full_readback_verified'],
        all(r['original_factors']['reference_binding']['checkpoint_sha256'] == p['checkpoint']['sha256'] and r['original_factors']['reference_binding']['final_model_sha256'] == model for r in reports),
        all(x['cache_sha256'] == p['cache_manifest']['sha256'] for x in plans),
        all(x['scorer_signature'] == binding['factor_scorer_signature'] and x['model_binding']['frozen_cache_identity'] == binding['frozen_cache_identity'] for x in plans),
        pre['kind'] == 'rbf_final_refit_main_prerequisite_for_capacity_teacher_v1' and pre['main_prerequisite_verified'] is True and pre['teacher_runtime_or_targets_admitted'] is False,
        pre['main_task_id'] == m['task_id'] and pre['seed'] == seed and pre['final_model_sha256'] == model and pre['main_acceptance_sha256'] == c['main_sha256'] and pre['byte_admission_sha256'] == c['byte_sha256'] and len(pre['sequence_proof_sha256']) == 46,
        c['labels'] == 5560061 and all(type(r['numeric']['labels']) is int for r in reports),
        m['atol'] == m['rtol'] == 1e-8 and all(r[q]['atol'] == r[q]['rtol'] == 1e-8 for r in reports for q in ('numeric','trajectory')),
        m['conditional_full_legal_action_search_and_declared_gap_verified'] is (m['capacity_undecided_component_decisions'] == 0),
        c['no_capacity_or_posterior_optimum_claim'],
        c['strict_pipeline_isolated_selection'] is False,
        c['all_original_main_scopes_verified'],
        c['all46_same_database_six_scopes_verified'],
        c['GT_read'] is c['test_read'] is False and c['cache_train_only_verified'],
        all(isinstance(r[q]['max_abs_error'], (int,float)) and not isinstance(r[q]['max_abs_error'], bool) and math.isfinite(r[q]['max_abs_error']) and r[q]['max_abs_error'] >= 0 for r in reports for q in ('numeric','trajectory')),
        type(m['capacity_undecided_component_decisions']) is int and m['capacity_undecided_component_decisions'] >= 0 and c['teacher_capacity_counts_verified'],
        c['raw_probe_witness_recipe'] == 'exclusive_raw_search_before_after_probe_witness_v1' and c['initial_search_witness_recipe'] == 'exclusive_all_live_initial_search_and_catalog_v1',
        c['original_exporter_roles_verified'],
        c['complete_source_aware_evidence_roles_verified'],
        dict(state=config['state'], **config['limits']) == binding['configuration'] and binding['solver_backend'] == BACKEND,
        c['original_exporter_source_bytes_verified'],
    ]
    require(len(checks) == len(audit['original_gate_conditions']) == 48, 'complete48 condition mapping required')
    function=next(n for n in ast.parse(Path(__file__).read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='contract48')
    expressions=next(n.value.elts for n in function.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='checks' for t in n.targets))
    require(len(expressions)==48,'explicit predicate trace count')
    rows = []
    for i,(old,ok) in enumerate(zip(audit['original_gate_conditions'], checks), 1):
        require(ok is True, 'original condition %d failed: %s' % (i, old['diagnostic']))
        rows.append(dict(id=i, condition_id=old['function']+':'+str(old['line']),original_function=old['function'], original_line=old['line'], original_condition=old['condition'],
                         actual_predicate=ast.unparse(expressions[i-1]),actual_predicate_AST_sha256=sha(ast.dump(expressions[i-1],include_attributes=False).encode()),
                         mapping='actual mixed producer/evidence semantics; legacy expression not rewritten', passed=True))
    return rows


def verify_bundle(root, catalog_sha, request_sha):
    pins, pins_sha = load_pins(); reader = load_reader(pins,root,catalog_sha); e = reader.Evidence(root, catalog_sha)
    require('consumer_request' in e.catalog['roots'], 'missing complete46 actual consumer request; pilot is not admitted')
    require(e.catalog['roots']['consumer_request']['sha256'] == request_sha, 'request SHA mismatch')
    request = e.named('consumer_request')
    source_pins = e.named('source_pins'); data = e.json(source_pins['inputs']['manifest'])
    rows = complete_records(request, sorted(r['sequence_id'] for r in data['rows']))
    sealed=e.json(source_pins['inputs']['sealed_index'])
    require(sealed['archive_member_readback_complete']==sealed['exact_serialization_complete']==46 and sealed['not_registered']==[], 'original complete byte/serialization coverage')
    sealed_by_id={r['sequence']:r for r in sealed['sequences']};require(len(sealed_by_id)==46,'unique original sealed sequences')
    with tarfile.open(fileobj=io.BytesIO(e.raw(source_pins['inputs']['legacy_bridge_archive'])),mode='r:*') as archive:
        raw_binder=archive.extractfile(source_pins['legacy_member']).read()
    require(sha(raw_binder)==source_pins['legacy_member_sha256'],'original serialized-group binding source')
    binder,_=reader.predicates(raw_binder,['bind_sequence'])
    audit = e.json(pins['sources']['consumer_audit']); roles = e.json(pins['sources']['source_roles'])
    require(audit['original_gate_condition_count'] == 48, 'original gate count')
    require(audit['original_gate_conditions']==pins['original_conditions'],'original condition identities/order')
    e.raw(audit['frozen_gate']); e.raw(audit['frozen_trainer'])
    producer_sources = data['source_bindings']['expected_runtime_sources_by_producer']
    require(set(producer_sources) == set(PRODUCERS), 'actual production sources')
    assignments = {r['sequence_id']:r['source_task'] for r in data['rows']}
    require(assignments == roles['producer_sequence_assignments'] == {r['sequence_id']:r['source_task'] for r in rows}, 'actual source assignment')
    for producer, files in roles['actual_runtime_source_files'].items():
        require(set(files) == set(producer_sources[producer]) and len(files) == 130, 'complete producer source files')
        for name, rec in files.items():
            require(rec['sha256'] == producer_sources[producer][name], 'producer source SHA'); e.raw(rec)
    consumer_sources = pins['consumer_allocation_sources']
    require(TRAINING_ONLY <= set(consumer_sources), 'training roles missing')
    for rec in roles['exact_shared_feature_modules']:
        e.raw(rec)
    for rec in audit['allocation_source_files']:
        e.raw(rec)
    # Original predicates are compiled verbatim; no numerical oracle is called.
    mixed, _ = reader.predicates(e.named('mixed_predicates', False), ['validate_main', 'bind_group'],
        ('MAIN_FLAGS','PINS','PREREQUISITE_SHA'), dict(require=require, Counter=Counter))
    original, _ = reader.predicates(e.named('original_five', False), [], ('TRAJECTORY_FLAGS','ORDER'))
    five, _ = reader.predicates(e.named('five_predicates', False), ['validate'], namespace=dict(original=original))
    six, _ = reader.predicates(e.named('six_predicates', False), ['sequence_context','cross_scope'], namespace=dict(original=original,remaining=five))
    main, byte = [e.json(audit['reusable_main_lineage'][k]) for k in ('main','byte')]
    pre = e.json(request['main_prerequisite']); mixed.validate_main(main,byte,pre,data,audit)
    require(request['main_prerequisite']['sha256'] == mixed.PREREQUISITE_SHA, 'main prerequisite fixed source')
    scope,schema,cache = e.named('scope_request'),e.named('schema'),e.named('cache')
    req = scope['complete_supplement_request']; require(req['scope_order'] == list(reader.ORDER) and req['oracles'] == schema['original_oracles'], 'original five scopes')
    sources = dict(req['oracles'],versioned_structure=schema['versioned_structure'])
    sources.update({'cache_dependency/'+k:v for k,v in cache['sources'].items()}); sources['independent_root_tree'] = e.catalog['roots']['independent_root_tree']
    require(sources['independent_root_tree']['sha256'] == pins['original_root_tree_sha256'], 'original tree')
    for rec in sources.values(): e.raw(rec)
    base = dict(request=req,sources=sources,cache=cache)
    records = [r['actual_target_record'] for r in rows]; reference=None; family_checks={};assembly_plans={}
    for protocol in sorted({r['protocol'] for r in records}):
        value, digest = target_family(reader,e,protocol,[r for r in records if r['protocol']==protocol],pins)
        require(reference is None or reference == value['reference'], 'factor reference mismatch')
        reference=value['reference'];family_checks[protocol]=dict(loop_AST_sha256=digest,sequences=value['sequences'])
        family_root={'restored112_payload_cache':'restored_manifest','a100_payload_cache':'a100_manifest','3090_jumps_once':'jumps_manifest'}[protocol]
        assembly_plans[protocol]=sha(canonical(e.named(family_root)['published_plan']))
    require(reference['per_sequence_rows'] == e.catalog['expected_factor_rows'], 'complete original factor rows')
    actual = {r['sequence_id']:r for r in data['rows']}; reports=[];plans=[]; group_refs=[]; all_values=[]
    expected_new = [r['sequence_id'] for r in rows if r['sequence_id']!='0087']
    for row in rows:
        sid=row['sequence_id']; context=six.sequence_context(base,data,reference,sid)
        report=target_transport(reader,e,row['actual_target_record'],pins,expected_new)
        joined=dict(sequence_id=sid,source_task=row['source_task'],archive_sha256=row['archive_sha256'],database_sha256=row['database_sha256'],
                    events=row['events'],labels=row['labels'],factors=row['factors'],five_scope_receipt=row['five_scope_receipt'],
                    original_five_reports=row['original_five_reports'],six_scopes_numerically_joined_for_this_exact_database=True)
        values=reader.five_evidence(e,row,joined,data,context); five.validate(values,context); six.cross_scope(report,values,context,reference)
        candidate=dict(row,groups=row['group_count'],priority_training_admitted=False);mixed.bind_group(candidate,report,joined,actual[sid])
        sealed_row=sealed_by_id[sid]
        require(row['serialization_receipt']['path']==sealed_row['serialization_receipt']
                and row['serialization_receipt']['sha256']==sealed_row['serialization_receipt_sha256'],'original serialization receipt identity')
        serial=e.json(row['serialization_receipt'])
        bound=binder.bind_sequence(actual[sid],sealed_row,serial,row['groups']['path'],row['groups']['sha256'])
        require(bound['events']==row['events'] and bound['groups']==row['group_count'] and bound['labels']==row['labels'],'original serialization counts')
        e.raw(dict(path=sealed_row['transport_receipt'],sha256=sealed_row['transport_receipt_sha256']))
        e.raw(row['groups']); group_refs.append(row['groups'])
        native_plan=next(x for x in actual[sid]['storage']['members'] if x['path']=='plan.json')
        require(row['production_plan']['sha256']==native_plan['sha256'] and row['production_plan']['bytes']==native_plan['bytes'],'original plan member binding')
        plan=e.json(row['production_plan']);require(report['native_streams']['native_plan_sha256']==row['production_plan']['sha256'],'native plan SHA')
        require(plan['expected_sequences']==[sid] and plan['expected_events']==row['events'],'per-sequence original schedule')
        require(plan['source_sha256']==producer_sources[row['source_task']], 'production plan exact source map')
        require(data['registered'][row['source_task']][actual[sid]['artifact']]==dict(sha256=row['archive_sha256'],bytes=actual[sid]['archive_bytes']),'registered source archive')
        reports.append(report);plans.append(plan);all_values.append(values)
    # The complete immutable production manifest already binds receipt, release,
    # registration, source expectation and every original metadata snapshot.
    for path,digest in data['collected_metadata_snapshots'].items(): e.raw(dict(path=path,sha256=digest))
    require(data['receipt']['failure'] is None and data['receipt']['all_46_sequences_7445_events_completed'] is True,'production receipt completion')
    require(data['receipt']['plan']==data['published_plan'] and data['receipt']['task_id']==data['collection_task'],'production receipt plan/task')
    require(data['release']['old_task']==data['old_source_task'] and data['release']['new_task']==data['collection_task']
            and data['release']['full_registered_archive_and_member_readback'] is True,'11-source release')
    require(all(x['model_binding']==plans[0]['model_binding'] and x['scorer_signature']==plans[0]['scorer_signature'] for x in plans),'common model and scorer')
    binding=request['training_binding']; require(binding['factor_implementation_sha256']==pins['factor_implementation_sources'],'original factor implementation')
    roles_verified=all(not TRAINING_ONLY.intersection(m) for m in producer_sources.values())
    feature_paths=pins['shared_feature_paths']
    require(all(m[n]==consumer_sources[n] for m in producer_sources.values() for n in feature_paths),'shared feature implementation')
    require(request['raw_probe_witness_recipe']==pins['raw_probe_witness_recipe'] and request['initial_search_witness_recipe']==pins['initial_search_witness_recipe'],'raw witness recipe')
    require(request['GT_read'] is request['test_read'] is False and request['strict_pipeline_isolated_selection'] is False,'train boundary claims')
    require(request['capacity_undecided_counted_as_optimal'] is request['exact_identity_loss_or_posterior_optimum_target_claimed'] is False,'capacity/optimum claim')
    cache_ref=next(r for r in cache['constructor_read_files'] if r['sha256']==data['published_plan']['cache_manifest']['sha256'])
    cache_manifest=e.json(cache_ref)
    require(cache_manifest['split']=='train' and cache_manifest['gt_in_cache'] is False
            and cache_manifest['test_payloads_read'] is False,'cache train-only without GT/test')
    for rec in pins['original_exporters'].values(): e.raw(rec)
    context=dict(plan=data['published_plan'],main=main,byte=byte,prerequisite=pre,plans=plans,reports=reports,producer_sources=producer_sources,
        consumer_sources=consumer_sources,binding=binding,main_sha256=audit['reusable_main_lineage']['main']['sha256'],byte_sha256=audit['reusable_main_lineage']['byte']['sha256'],labels=sum(r['labels'] for r in rows),
        production_plan_refs=[r['production_plan'] for r in rows],target_records=records,verifier_assembly_plan_sha256_by_protocol=assembly_plans,
        actual_producer_sources_verified=roles_verified,shared_feature_sources_verified=True,main_kinds_verified=True,all_actual_target_kinds_verified=True,
        main_driver_verified=True,target_driver_chain_verified=True,frozen_numeric_operator_chain_verified=True,all46_same_database_six_scopes_verified=True,
        production_receipt_and_member_SHA_verified=True,production_task_and_artifact_identity_verified=True,actual_sequence_plan_bytes_verified=True,
        registered_archives_and_full_readback_verified=True,no_capacity_or_posterior_optimum_claim=main['full_model_posterior_optimum_regret_independently_computed'] is False,
        strict_pipeline_isolated_selection=False,all_original_main_scopes_verified=True,GT_read=False,test_read=False,cache_train_only_verified=True,
        teacher_capacity_counts_verified=all(type(v['action']['capacity_undecided_component_decisions']) is int and v['action']['capacity_undecided_component_decisions']>=0 for v in all_values),
        raw_probe_witness_recipe=request['raw_probe_witness_recipe'],initial_search_witness_recipe=request['initial_search_witness_recipe'],
        original_exporter_roles_verified=set(pins['original_exporters'])==set(pins['original_exporter_names']),
        complete_source_aware_evidence_roles_verified=True,original_exporter_source_bytes_verified=True)
    trace=contract48(audit,context);e.recheck()
    return dict(request=request,rows=rows,pins=pins,pins_sha256=pins_sha,reader=reader,evidence=e,producer_sources=producer_sources,
                consumer_sources=consumer_sources,condition_trace=trace,family_checks=family_checks,scope_values=all_values)


def validate_training_manifest(manifest,result):
    """Bind the actual trainer input, not only the evidence request that made it."""
    pins=result['pins'];request=result['request'];info=manifest['mixed_source_admission']
    require(manifest['source_sha256']==result['consumer_sources'],'frozen consumer sources only')
    require(manifest['producer_runtime_sources_by_task']==result['producer_sources'],'separate actual producer sources')
    require(manifest['sequence_producer']=={r['sequence_id']:r['source_task'] for r in result['rows']},'actual manifest producer assignment')
    require(manifest['raw_probe_witness_recipe']==request['raw_probe_witness_recipe']==pins['raw_probe_witness_recipe'],'actual manifest raw witness recipe')
    require(manifest['initial_search_witness_recipe']==request['initial_search_witness_recipe']==pins['initial_search_witness_recipe'],'actual manifest initial witness recipe')
    require(manifest['exporter_source_sha256']=={name:rec['sha256'] for name,rec in pins['original_exporters'].items()},'actual manifest exact exporter source set/SHA')
    interface=pins['feature_interface']
    require(manifest['kind']==MANIFEST_KIND and manifest['feature_recipe']==interface['RECIPE']
            and manifest['target_recipe']==interface['TARGET'] and manifest['feature_names']==interface['FEATURES'],'actual manifest feature/target recipe')
    require(manifest['fixture'] is False and manifest['split']=='train' and manifest['full_official_train_trace'] is True
            and manifest['upstream_identity_seed']==3407 and manifest['solver_backend']==BACKEND,'actual full real train manifest')
    require(manifest['strict_pipeline_isolated_selection'] is False and manifest['paper_eligible'] is False,'actual manifest scope claims')
    require(info['kind']=='explicit_mixed_teacher_actual_consumer_v1' and info['original_single_source_gate_executed'] is False
            and info['old_gate_remains_rejecting'] is True and info['combined_executed_source_map_created'] is False,'actual admission source roles')
    require(not {'independent_admission_plan','independent_admission_files'}.intersection(manifest),'legacy admission must not be fabricated')
    expected=[dict(sequence_id=r['sequence_id'],path='groups/'+r['sequence_id']+'.jsonl',sha256=r['groups']['sha256'],groups=r['group_count'],rows=r['labels']) for r in result['rows']]
    require(manifest['shards']==expected and manifest['binding']==result['request']['training_binding'],'training input changed')
    require(info['adapter_sha256']==sha(Path(__file__).read_bytes()) and info['source_pins_sha256']==result['pins_sha256'],'actual adapter identity')
    return expected


def verify_exported(root, manifest):
    """Called explicitly by the one-call adapted frozen fit_priority function."""
    info=manifest['mixed_source_admission'];rel=PurePosixPath(info['bundle_relative_path'])
    require(str(rel)=='evidence','actual evidence must remain below the training root')
    bundle=ordinary(root)/str(rel)
    result=verify_bundle(bundle,info['catalog_sha256'],info['request_sha256'])
    expected=validate_training_manifest(manifest,result)
    for record in expected:
        path=ordinary(root)/record['path'];require(sha(path.read_bytes())==record['sha256'],'training group bytes changed')
    return result
