"""Bounded offline controls. No teacher oracle, model, remote call or full46 fixture.

Schedule-only fixtures contain no numerical reports and are never serialized as
qualified evidence. Their acceptance by a shape predicate is not admission.
"""
from pathlib import Path
from collections import Counter
import ast
import copy
import hashlib
import json
import tempfile
import sys
import mixed_admission as m
import run_source_bound_priority as runner


def run():
    pins,pins_sha=m.load_pins();results=[]
    def ok(name,condition):
        assert condition,name;results.append(dict(name=name,passed=True))
    def reject(name,func):
        try:func()
        except (ValueError,KeyError,AssertionError,FileNotFoundError,StopIteration):results.append(dict(name=name,rejected=True))
        else:raise AssertionError('invalid boundary accepted: '+name)
    for rec in pins['sources'].values():m.read_ref(rec)
    ok('all_original_source_pin_bytes',True)
    raw=m.read_ref(pins['sources']['trainer']);candidate,proof=runner.adapted_fit_ast(raw)
    ok('one_call_adaptation_original_AST',proof['changed_calls']==1 and proof['reverse_adaptation_full_AST_equals_original']
       and proof['original_fit_source_sha256']==pins['sources']['trainer']['sha256'])
    calls=[n for n in ast.walk(candidate) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
           and isinstance(n.func.value,ast.Name) and n.func.value.id=='mixed_admission']
    ok('explicit_named_adapter_no_import_substitution',len(calls)==1 and proof['import_namespace_monkeypatch'] is False)
    ok('frozen_consumer_source_assertions_unchanged',sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='allocation_sources' for n in ast.walk(candidate))==2)
    reject('missing_admission_call',lambda:runner.adapted_fit_ast(raw.replace(b'verify_exported(data, manifest)',b'wrong_admission(data, manifest)')))
    reject('changed_call_arguments',lambda:runner.adapted_fit_ast(raw.replace(b'verify_exported(data, manifest)',b'verify_exported(manifest, data)')))
    reject('removed_old_import',lambda:runner.adapted_fit_ast(raw.replace(b'from .exclusive_priority_admission import verify_exported',b'pass')))
    tree=ast.parse((m.HERE/'mixed_admission.py').read_bytes())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='contract48')
    checks=next(n.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='checks' for t in n.targets))
    audit=json.loads(m.read_ref(pins['sources']['consumer_audit']))
    ok('48_explicit_executable_mappings_no_omission',isinstance(checks,ast.List) and len(checks.elts)==48
       and audit['original_gate_conditions']==pins['original_conditions'])
    reader=m.load_reader(pins)
    roles=json.loads(m.read_ref(pins['sources']['source_roles']))
    role_raw=m.read_ref(pins['sources']['role_checker'])
    ns,_=reader.predicates(role_raw,['verify_roles'],('FEATURE_MODULES',),
        namespace=dict(PRODUCERS=m.PRODUCERS,Counter=Counter))
    oldgate,_=reader.predicates(m.read_ref(pins['sources']['original_gate']),['require','verify_teacher_sources'],('TRAINING_ONLY',))
    maps={task:{name:r['sha256'] for name,r in files.items()} for task,files in roles['actual_runtime_source_files'].items()}
    data=json.loads(m.read_ref(roles['input_manifest']))
    for producer,sources in maps.items():reject('legacy_gate_still_rejects_'+producer,lambda sources=sources:oldgate.verify_teacher_sources(sources,pins['consumer_allocation_sources']))
    role_args=dict(expected_maps=maps,actual_maps=copy.deepcopy(maps),rows=data['rows'],pinned_assignments=roles['producer_sequence_assignments'],
        training_only=set(m.TRAINING_ONLY),consumer_sources=pins['consumer_allocation_sources'],feature_interface=roles['feature_interface'],pinned_feature_interface=pins['feature_interface'])
    ok('real_11_35_source_roles',ns.verify_roles(**role_args))
    for name,mutate in [('merge_sources',lambda x:x['actual_maps'].__setitem__(next(iter(m.PRODUCERS)),dict(list(x['actual_maps'].values())[1]))),
        ('training_source_as_producer',lambda x:x['actual_maps'][next(iter(m.PRODUCERS))].update(x['consumer_sources'])),
        ('alter_feature_order',lambda x:x['feature_interface']['FEATURES'].reverse())]:
        changed=copy.deepcopy(role_args);mutate(changed);reject(name,lambda changed=changed:ns.verify_roles(**changed))
    ids=sorted(r['sequence_id'] for r in data['rows']);byid={r['sequence_id']:r for r in data['rows']}
    factors={r['sequence_id']:r['factor_parity']['expected_rows'] for rank in data['receipt']['ranks'] for r in rank['sequences']}
    rows=[]
    for sid in ids:
        r=byid[sid];rows.append(dict(sequence_id=sid,source_task=r['source_task'],events=r['serialized_counts']['events'],
            labels=r['serialized_counts']['labels'],group_count=r['serialized_counts']['groups'],factors=factors[sid],
            actual_target_record=dict(protocol='restored112_payload_cache' if sid=='0087' else '3090_jumps_once'),
            five_scope_receipt={},original_five_reports={},groups={},serialization_receipt={},production_plan={}))
    request=dict(kind=m.REQUEST_KIND,fixture=False,dataset='spd',split='train',seed=3407,semantic_ATOL_RTOL=m.TOL,factor_ATOL_RTOL=m.FTOL,sequences=rows)
    ok('schedule_shape_only_is_not_numeric_admission',len(m.complete_records(request,ids))==46)
    mutations=[('missing_sequence',lambda x:x['sequences'].pop()),('duplicate_sequence',lambda x:x['sequences'].__setitem__(0,x['sequences'][1])),
        ('changed_training_order',lambda x:x['sequences'].reverse()),('changed_seed',lambda x:x.__setitem__('seed',1337)),
        ('test_split',lambda x:x.__setitem__('split','test')),('fixture_teacher',lambda x:x.__setitem__('fixture',True)),
        ('relaxed_semantics',lambda x:x.__setitem__('semantic_ATOL_RTOL',[1e-4,1e-4])),
        ('relaxed_factors',lambda x:x.__setitem__('factor_ATOL_RTOL',[1e-3,1e-3])),
        ('missing_five_scopes',lambda x:x['sequences'][0].pop('five_scope_receipt')),
        ('missing_factor_rows',lambda x:x['sequences'][0].__setitem__('factors',0)),
        ('wrong_producer',lambda x:x['sequences'][0].__setitem__('source_task','unknown')),
        ('unknown_verifier',lambda x:x['sequences'][0]['actual_target_record'].__setitem__('protocol','future_unadmitted')),
        ('fake_old0087_verifier',lambda x:x['sequences'][0]['actual_target_record'].__setitem__('protocol','restored112_payload_cache')),
        ('missing_original_plan',lambda x:x['sequences'][0].pop('production_plan'))]
    for name,change in mutations:
        value=copy.deepcopy(request);change(value);reject(name,lambda value=value:m.complete_records(value,ids))
    # Isolated field-binding fixture only; no numerical/evidence acceptance and
    # no manifest file is created. Full entry still verifies46 before this.
    fixture_row=dict(sequence_id='0087',source_task=data['collection_task'],groups={'sha256':'c'*64},group_count=1,labels=1)
    field_result=dict(pins=pins,pins_sha256=pins_sha,rows=[fixture_row],consumer_sources=pins['consumer_allocation_sources'],producer_sources=maps,
        request=dict(raw_probe_witness_recipe=pins['raw_probe_witness_recipe'],initial_search_witness_recipe=pins['initial_search_witness_recipe'],training_binding={}))
    field_manifest=dict(kind=m.MANIFEST_KIND,feature_recipe=pins['feature_interface']['RECIPE'],target_recipe=pins['feature_interface']['TARGET'],
        feature_names=pins['feature_interface']['FEATURES'],source_sha256=pins['consumer_allocation_sources'],producer_runtime_sources_by_task=maps,
        sequence_producer={'0087':data['collection_task']},raw_probe_witness_recipe=pins['raw_probe_witness_recipe'],
        initial_search_witness_recipe=pins['initial_search_witness_recipe'],exporter_source_sha256={k:v['sha256'] for k,v in pins['original_exporters'].items()},
        fixture=False,split='train',full_official_train_trace=True,upstream_identity_seed=3407,solver_backend=m.BACKEND,
        strict_pipeline_isolated_selection=False,paper_eligible=False,binding={},
        shards=[dict(sequence_id='0087',path='groups/0087.jsonl',sha256='c'*64,groups=1,rows=1)],
        mixed_source_admission=dict(kind='explicit_mixed_teacher_actual_consumer_v1',original_single_source_gate_executed=False,
            old_gate_remains_rejecting=True,combined_executed_source_map_created=False,adapter_sha256=m.sha((m.HERE/'mixed_admission.py').read_bytes()),source_pins_sha256=pins_sha))
    ok('actual_manifest_fields_bound_after_full_evidence',len(m.validate_training_manifest(field_manifest,field_result))==1)
    mutations=[('manifest_raw_recipe_tamper',lambda x:x.__setitem__('raw_probe_witness_recipe','changed')),
        ('manifest_initial_recipe_tamper',lambda x:x.__setitem__('initial_search_witness_recipe','changed')),
        ('manifest_exporter_sha_tamper',lambda x:x['exporter_source_sha256'].__setitem__(next(iter(x['exporter_source_sha256'])),'0'*64)),
        ('manifest_exporter_removed',lambda x:x['exporter_source_sha256'].pop(next(iter(x['exporter_source_sha256'])))),
        ('manifest_exporter_extra',lambda x:x['exporter_source_sha256'].__setitem__('unregistered.py','0'*64)),
        ('manifest_producer_assignment_changed',lambda x:x['sequence_producer'].__setitem__('0087',data['old_source_task'])),
        ('manifest_feature_recipe_changed',lambda x:x.__setitem__('feature_recipe','changed')),
        ('manifest_fake_legacy_admission',lambda x:x.__setitem__('independent_admission_files',{}))]
    for name,change in mutations:
        value=copy.deepcopy(field_manifest);change(value);reject(name,lambda value=value:m.validate_training_manifest(value,field_result))
    # A real preserved0087 pilot is deliberately insufficient. Supply the
    # reader bytes to its otherwise unmodified catalog without numerical data.
    pilot=m.HERE.parent/'portable-evidence-reader-preparation-v2-20261029'
    original_catalog=json.loads((pilot/'catalog.json').read_bytes())
    with tempfile.TemporaryDirectory(prefix='consumer-boundary-',dir=m.HERE) as tmp:
        root=Path(tmp);rec=pins['sources']['portable_reader'];(root/'reader.py').write_bytes(m.read_ref(rec))
        catalog=copy.deepcopy(original_catalog)
        catalog['files'].append(dict(source_path=rec['path'],relative_path='reader.py',bytes=rec['bytes'],sha256=rec['sha256']))
        raw=m.canonical(catalog);(root/'catalog.json').write_bytes(raw)
        reject('real_pilot_cannot_create_trainable_manifest',lambda:m.verify_bundle(root,m.sha(raw),'0'*64))
        ok('rejected_pilot_no_manifest',not (root/'manifest.json').exists())
    auth=dict(kind='mixed_priority_training_once_authorization_v1',approved=True,execution_count=1,manifest_sha256='a'*64,source_pins_sha256=pins_sha,
        scope='priority_training_seed3407_full46_once',direct_human_reply_received=True,
        entry_sha256=m.sha((m.HERE/'run_source_bound_priority.py').read_bytes()),adapter_sha256=m.sha((m.HERE/'mixed_admission.py').read_bytes()),
        semantic_ATOL_RTOL=m.TOL,factor_ATOL_RTOL=m.FTOL,epochs=10,hidden=32,learning_rate=.001,selection='minimum_train_sequence_holdout_mse_earliest_tie')
    runtime=dict(kind='mixed_priority_exact_Linux_runtime_admission_v1',passed=True,model_training_executed=False,
        entry_sha256=auth['entry_sha256'],adapter_sha256=auth['adapter_sha256'],source_pins_sha256=pins_sha,manifest_sha256=auth['manifest_sha256'],
        torch_version='2.6.0+cu124',numpy_version='1.26.4',CPU_threads=1,CUDA_disabled=True,all_frozen_consumer_sources_SHA_verified=True,consumer_load_and_source_boundary_checks_passed=True)
    for name,mutate in [('unapproved',lambda a,r:a.__setitem__('approved',False)),('repeated_attempt',lambda a,r:a.__setitem__('execution_count',2)),
        ('wrong_manifest',lambda a,r:a.__setitem__('manifest_sha256','b'*64)),('changed_epochs',lambda a,r:a.__setitem__('epochs',9)),
        ('changed_selection',lambda a,r:a.__setitem__('selection','last_epoch')),('wrong_torch',lambda a,r:r.__setitem__('torch_version','2.4.1')),
        ('changed_CPU_reference_threads',lambda a,r:r.__setitem__('CPU_threads',2)),('unqualified_runtime',lambda a,r:r.__setitem__('passed',False))]:
        a,r=copy.deepcopy(auth),copy.deepcopy(runtime);mutate(a,r);reject(name,lambda a=a,r=r:runner.execution_gate(a,r,dict(sha256='a'*64),pins_sha))
    visible=copy.deepcopy(runtime);visible['CUDA_disabled']=False
    ok('GPU_visibility_permitted_for_unchanged_CPU_reference',runner.execution_gate(auth,visible,dict(sha256='a'*64),pins_sha))
    ok('no_model_or_tensor_library_loaded','torch' not in sys.modules and 'numpy' not in sys.modules)
    return dict(kind='actual_mixed_priority_consumer_offline_boundary_controls_v1',controls=results,count=len(results),all_passed=True,
        AST_adaptation=proof,real_full46_numeric_evidence_used=False,model_executed=False,training_manifest_created=False,
        Linux_runtime_admitted=False,numeric_acceptance_added=0,source_files={p.name:runner.reference(p) for p in sorted(m.HERE.iterdir()) if p.is_file()})


if __name__=='__main__':print(json.dumps(run(),indent=2,ensure_ascii=False))
