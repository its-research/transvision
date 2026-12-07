"""Explicit actual consumer: complete evidence -> manifest -> authorized fit.

Default --admit is evidence-only. --train additionally requires a separately
qualified exact Linux runtime and a manifest/entry-bound one-attempt authority.
No remote scheduling, publication, retry, source changes, or hidden import swap.
"""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
import time
import mixed_admission

HERE=Path(__file__).resolve().parent
require=mixed_admission.require
sha=mixed_admission.sha
ordinary=mixed_admission.ordinary


def save(path,value):
    with ordinary(path).open('x') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def reference(path):
    p=ordinary(path);raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=sha(raw))


def adapted_fit_ast(raw):
    original=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='fit_priority')
    candidate=copy.deepcopy(original);changed=[]
    for node in ast.walk(candidate):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='verify_exported':
            require(len(node.args)==2,'original admission arguments')
            require([ast.dump(x,include_attributes=False) for x in node.args]==[ast.dump(ast.Name(id=x,ctx=ast.Load()),include_attributes=False) for x in ('data','manifest')]
                    and not node.keywords,'original admission call')
            node.func=ast.Attribute(value=ast.Name(id='mixed_admission',ctx=ast.Load()),attr='verify_exported',ctx=ast.Load());changed.append(node)
    require(len(changed)==1,'exactly one explicit admission call substitution')
    reverse=copy.deepcopy(candidate)
    for node in ast.walk(reverse):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='mixed_admission':
            require(node.func.attr=='verify_exported','unexpected adapter call');node.func=ast.Name(id='verify_exported',ctx=ast.Load())
    dump=lambda n:ast.dump(n,include_attributes=False)
    require(dump(reverse)==dump(original),'every other fit AST node must equal frozen original')
    imports=[n for n in ast.walk(candidate) if isinstance(n,ast.ImportFrom) and n.module=='exclusive_priority_admission']
    require(len(imports)==1 and imports[0].level==1 and [x.name for x in imports[0].names]==['verify_exported'],'old gate import must remain unchanged')
    return candidate,dict(original_fit_source_sha256=sha(raw),original_fit_AST_sha256=sha(dump(original).encode()),adapted_fit_AST_sha256=sha(dump(candidate).encode()),
        reverse_adaptation_full_AST_equals_original=True,changed_calls=1,old_gate_import_preserved=True,
        old_gate_imported_not_executed=True,import_namespace_monkeypatch=False,
        training_selection_and_weight_export_AST_unchanged=True)


def admit(bundle,catalog_sha,request_sha,output):
    result=mixed_admission.verify_bundle(bundle,catalog_sha,request_sha)
    output=ordinary(output);require(not output.exists() and output.parent.is_dir(),'new output directory required')
    pins=result['pins']; _,ast_proof=adapted_fit_ast(result['evidence'].raw(pins['sources']['trainer']))
    require(ast_proof['original_fit_source_sha256']==pins['sources']['trainer']['sha256'],'original trainer full source byte pin')
    output.mkdir();dest=output/'evidence';dest.mkdir();e=result['evidence']
    # Copy only already catalogued evidence; original JSON bytes and source IDs
    # remain unchanged. No decoding/reserializing group payloads or reports.
    for source,rec in e.records.items():
        src=ordinary(bundle)/rec['relative_path'];target=dest/rec['relative_path'];target.parent.mkdir(parents=True,exist_ok=True)
        require(sha(src.read_bytes())==rec['sha256'],'catalog input changed before materialization')
        shutil.copyfile(src,target);require(target.stat().st_size==rec['bytes'] and sha(target.read_bytes())==rec['sha256'],'materialization SHA')
    shutil.copyfile(ordinary(bundle)/'catalog.json',dest/'catalog.json')
    groups=output/'groups';groups.mkdir();shards=[]
    for row in result['rows']:
        rec=e.records[row['groups']['path']];target=groups/(row['sequence_id']+'.jsonl')
        # Local same-volume immutable-byte reuse; original source stays present.
        try:os.link(dest/rec['relative_path'],target)
        except OSError:shutil.copyfile(dest/rec['relative_path'],target)
        require(sha(target.read_bytes())==row['groups']['sha256'],'group copy SHA')
        shards.append(dict(sequence_id=row['sequence_id'],path='groups/'+target.name,sha256=row['groups']['sha256'],groups=row['group_count'],rows=row['labels']))
    interface=pins['feature_interface'];request=result['request'];rows=result['rows']
    manifest=dict(kind=mixed_admission.MANIFEST_KIND,split='train',fixture=False,solver_backend=mixed_admission.BACKEND,
        binding=request['training_binding'],upstream_identity_seed=3407,feature_recipe=interface['RECIPE'],feature_names=interface['FEATURES'],
        target_recipe=interface['TARGET'],source_sha256=result['consumer_sources'],full_official_train_trace=True,shards=shards,
        producer_runtime_sources_by_task=result['producer_sources'],sequence_producer={r['sequence_id']:r['source_task'] for r in rows},
        exporter_source_sha256={k:v['sha256'] for k,v in pins['original_exporters'].items()},
        raw_probe_witness_recipe=pins['raw_probe_witness_recipe'],initial_search_witness_recipe=pins['initial_search_witness_recipe'],
        mixed_source_admission=dict(kind='explicit_mixed_teacher_actual_consumer_v1',bundle_relative_path='evidence',catalog_sha256=catalog_sha,
            request_sha256=request_sha,source_pins_sha256=result['pins_sha256'],adapter_sha256=sha((HERE/'mixed_admission.py').read_bytes()),
            original_single_source_gate_executed=False,old_gate_remains_rejecting=True,combined_executed_source_map_created=False),
        strict_pipeline_isolated_selection=False,paper_eligible=False)
    save(output/'manifest.json',manifest)
    mixed_admission.verify_exported(output,manifest)
    save(output/'actual-consumer-admission.json',dict(kind='mixed_teacher_actual_priority_consumer_admission_v1',
        manifest=reference(output/'manifest.json'),original48_semantic_conditions=result['condition_trace'],AST_adaptation=ast_proof,
        target_family_checks=result['family_checks'],complete_teacher_evidence_consumed=True,training_started=False,
        remaining=['Qualified exact Linux runtime and one-execution authority.','Independent selected checkpoint and tracking runtime admission.'],
        legacy_receipts_created=False,original_single_source_expressions_claimed_to_accept_mixed_sources=False))
    return reference(output/'manifest.json')


def execution_gate(authority,runtime,manifest_ref,pins_sha,*,actual=None):
    require(authority['kind']=='mixed_priority_training_once_authorization_v1' and authority['approved'] is True
            and authority['execution_count']==1,'one actual priority execution authority required')
    require(authority['scope']=='priority_training_seed3407_full46_once' and authority['direct_human_reply_received'] is True,
            'explicit scope-bound training authority required')
    require(authority['manifest_sha256']==manifest_ref['sha256'] and authority['source_pins_sha256']==pins_sha
            and authority['entry_sha256']==sha(Path(__file__).read_bytes())
            and authority['adapter_sha256']==sha((HERE/'mixed_admission.py').read_bytes()),'authority bound to actual inputs and adapter')
    require(authority['semantic_ATOL_RTOL']==mixed_admission.TOL and authority['factor_ATOL_RTOL']==mixed_admission.FTOL,'authority original tolerance')
    require(authority['epochs']==10 and authority['hidden']==32 and authority['learning_rate']==0.001
            and authority['selection']=='minimum_train_sequence_holdout_mse_earliest_tie','original training budget/selection')
    require(runtime['kind']=='mixed_priority_exact_Linux_runtime_admission_v1' and runtime['passed'] is True
            and runtime['model_training_executed'] is False,'separate Linux runtime qualification required')
    require(runtime['entry_sha256']==authority['entry_sha256'] and runtime['adapter_sha256']==authority['adapter_sha256']
            and runtime['source_pins_sha256']==pins_sha and runtime['manifest_sha256']==manifest_ref['sha256'],'runtime actual consumer/source binding')
    require(runtime['torch_version']=='2.6.0+cu124' and runtime['numpy_version']=='1.26.4'
            and runtime['CPU_threads']==1,'original frozen versions and CPU reference threads')
    require(runtime['all_frozen_consumer_sources_SHA_verified'] is True and runtime['consumer_load_and_source_boundary_checks_passed'] is True,'actual Linux source admission')
    if actual is not None:
        require(actual==runtime['actual_runtime_identity'],'actual running environment differs from qualified environment')
        require(actual['system']=='Linux','qualified Linux required')
    return True


def train(data,manifest_sha,output,authority_ref,runtime_ref):
    data=ordinary(data);manifest_ref=reference(data/'manifest.json');require(manifest_ref['sha256']==manifest_sha,'manifest SHA')
    manifest=json.loads((data/'manifest.json').read_bytes());result=mixed_admission.verify_exported(data,manifest)
    authority=json.loads(mixed_admission.read_ref(authority_ref));runtime=json.loads(mixed_admission.read_ref(runtime_ref))
    execution_gate(authority,runtime,manifest_ref,result['pins_sha256'])
    require(platform.system()=='Linux','Linux admission cannot be exercised on Mac')
    output=ordinary(output);require(not output.exists(),'new one-attempt fit output required')
    # Reserve before any model import. A crash leaves this durable marker and
    # does not authorize another attempt or a different output path.
    attempt=data/('attempt-'+authority_ref['sha256']+'.started.json')
    save(attempt,dict(kind='mixed_priority_one_attempt_started_v1',started_unix=time.time(),output=str(output),authority=authority_ref,manifest=manifest_ref))
    frozen_root=ordinary(runtime['frozen_consumer_root'])
    for rec in result['pins']['frozen_consumer_source_files']:
        relative=Path(rec['path']).relative_to(result['pins']['frozen_consumer_root'])
        actual_rec=dict(rec,path=str(frozen_root/relative));mixed_admission.read_ref(actual_rec)
    require(not any(k=='transvision' or k.startswith('transvision.') for k in sys.modules),'fresh interpreter required')
    sys.path.insert(0,str(frozen_root))
    trainer=importlib.import_module('transvision.models.event_track_v2x.exclusive_allocation_training')
    actual_trainer=reference(trainer.__file__);original_trainer=result['pins']['sources']['trainer']
    require(actual_trainer['sha256']==original_trainer['sha256'] and actual_trainer['bytes']==original_trainer['bytes']
            and Path(trainer.__file__).relative_to(frozen_root)==Path(original_trainer['path']).relative_to(result['pins']['frozen_consumer_root']),'actual original trainer loaded')
    import torch
    import numpy
    actual=dict(system=platform.system(),machine=platform.machine(),hostname=platform.node(),python_executable=str(Path(sys.executable).resolve()),
                python_version=platform.python_version(),torch_version=torch.__version__,numpy_version=numpy.__version__,
                CPU_threads=torch.get_num_threads(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),CUDA_available=torch.cuda.is_available(),torch_default_device=str(torch.get_default_device()))
    require(actual['torch_version']=='2.6.0+cu124' and actual['numpy_version']=='1.26.4' and actual['CPU_threads']==1
            and actual['torch_default_device']=='cpu','actual original CPU reference device placement')
    execution_gate(authority,runtime,manifest_ref,result['pins_sha256'],actual=actual)
    candidate,proof=adapted_fit_ast(result['evidence'].raw(result['pins']['sources']['trainer']))
    ns=dict(vars(trainer));ns['mixed_admission']=mixed_admission
    exec(compile(ast.fix_missing_locations(ast.Module(body=[candidate],type_ignores=[])), '<versioned-mixed-admission-fit-only>', 'exec'),ns)
    try:
        receipt=ns['fit_priority'](data,manifest_sha,output,epochs=10,hidden=32,learning_rate=.001,require_full_train=True,select_best_train_holdout=True,seeds=(3407,))
        mixed_admission.verify_exported(data,manifest)
        save(output/'mixed-consumer-execution.json',dict(kind='mixed_priority_frozen_training_execution_v1',receipt=receipt,authority=authority_ref,
            runtime=runtime_ref,AST_adaptation=proof,actual_consumer_adapter=reference(HERE/'mixed_admission.py'),
            actual_entry=reference(__file__),source_pins_sha256=result['pins_sha256'],producer_sources=manifest['producer_runtime_sources_by_task'],
            original_training_source_sha256=manifest['source_sha256'],independent_checkpoint_accepted=False,paper_eligible=False))
    except BaseException as error:
        save(attempt.with_suffix('.terminal.json'),dict(status='failed',error_type=type(error).__name__,error=str(error),automatic_retry=False));raise
    save(attempt.with_suffix('.terminal.json'),dict(status='complete',independent_checkpoint_accepted=False,automatic_retry=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('admit');a.add_argument('--bundle',type=Path,required=True);a.add_argument('--catalog-sha256',required=True)
    a.add_argument('--request-sha256',required=True);a.add_argument('--output',type=Path,required=True)
    t=sub.add_parser('train');t.add_argument('--data',type=Path,required=True);t.add_argument('--manifest-sha256',required=True);t.add_argument('--output',type=Path,required=True)
    t.add_argument('--authority',type=Path,required=True);t.add_argument('--authority-sha256',required=True)
    t.add_argument('--runtime-admission',type=Path,required=True);t.add_argument('--runtime-admission-sha256',required=True)
    args=parser.parse_args();require(not sys.flags.optimize,'assertions enabled')
    if args.mode=='admit':print(json.dumps(admit(args.bundle,args.catalog_sha256,args.request_sha256,args.output)))
    else:
        ar=reference(args.authority);rr=reference(args.runtime_admission)
        require(ar['sha256']==args.authority_sha256 and rr['sha256']==args.runtime_admission_sha256,'authority/runtime SHA')
        train(args.data,args.manifest_sha256,args.output,ar,rr)


if __name__=='__main__':main()
