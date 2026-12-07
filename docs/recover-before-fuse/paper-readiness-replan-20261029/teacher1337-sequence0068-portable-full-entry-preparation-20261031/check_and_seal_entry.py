"""Exercise real portable source guards and seal one unused full-scope entry."""
from pathlib import Path
import ast, copy, datetime, hashlib, importlib.util, json, shutil, subprocess, sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent

def ref(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def checked(pin):
    assert ref(pin['path'])==pin
    return json.loads(Path(pin['path']).read_bytes())

def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def rejected(fn,name):
    try:fn()
    except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError):return name
    raise AssertionError('wrong evidence admitted: '+name)

def main():
    generated=json.loads((HERE/'prepared-single-entry.json').read_bytes());assert generated['actual_experiment_calls']==0
    all_entries=[];sources={}
    for source_pin in generated['entries']:
        source=checked(source_pin);sid=source['sequence'];d=Path(source_pin['path']).parent
        c=json.loads((d/f'first{sid}-complete-cache-candidate-contract.json').read_bytes())
        s=json.loads((d/'source_preparation.json').read_bytes());t=json.loads((d/'source_terminal.json').read_bytes())
        m=module(d/'batch_source_admission.py','local_provenance_'+sid)
        assert ref(d/'batch_source_admission.py')['sha256']==c['reader_sources']['batch_source_admission.py']['sha256']
        actual=m.admit_batch_source(s,t,c,d);assert len(actual)==7
        checks=['actual rank1 provenance accepted with all42 member and49 member-type proof chain']
        local_cases=[
            ('wrong_format',lambda a,b:a.update(source_receipt_format='ssh_batch')),
            ('wrong_kind',lambda a,b:b.update(kind='ssh_batch')),
            ('wrong_rank',lambda a,b:b.update(rank=7)),
            ('wrong_source_task',lambda a,b:a.update(source_task='other')),
            ('wrong_source_seed',lambda a,b:a.update(seed=3407)),
            ('wrong_source_events',lambda a,b:a.update(events=a['events']+1)),
            ('wrong_source_factors',lambda a,b:a.update(expected_factor_rows_not_executed=a['expected_factor_rows_not_executed']+1)),
            ('missing_sequence',lambda a,b:b['sequences'].pop()),
            ('not_all42_verified',lambda a,b:b.update(all_original42_stream_and_independent_disk_SHA_receipts_verified=False)),
            ('not_all49_verified',lambda a,b:b.update(original49_member_names_types_sizes_and_directories_checked=False)),
            ('registration_not_rechecked',lambda a,b:b.update(registered_artifact_before_after_passed=False)),
            ('false_SSH_transfer_claim',lambda a,b:b.update(source_transfer=True)),
            ('false_numerical_execution_claim',lambda a,b:b.update(numeric_execution=True)),
            ('false_new_qualification_claim',lambda a,b:b.update(new_teacher_qualified_sequences=1)),
            ('originals_not_preserved',lambda a,b:b.update(all_originals_preserved=False)),
            ('wrong_archive_hash',lambda a,b:b.update(archive_sha256='0'*64)),
            ('wrong_archive_bytes',lambda a,b:b.update(archive_bytes=1)),
            ('missing42_member',lambda a,b:b['files'].pop()),
            ('member_hash_mismatch',lambda a,b:b['files'][0].update(sha256='0'*64)),
            ('member_bytes_mismatch',lambda a,b:b['files'][0].update(bytes=1)),
            ('member_path_mismatch',lambda a,b:b['files'][0].update(path='/incorrect')),
            ('unsafe_member_name',lambda a,b:b['files'][0].update(archive_member='../bad')),
            ('missing_sequence_original',lambda a,b:a['original_files'].pop()),
            ('wrong_original_database',lambda a,b:a['database'].update(sha256='0'*64)),
        ]
        for name,mutate in local_cases:
            a,b=copy.deepcopy((s,t));mutate(a,b)
            checks.append(rejected(lambda:m.admit_source(a,b,checked),name))
        contract_cases=[('wrong_sequence','sequence_id','9999'),('wrong_seed','seed',3407),
            ('wrong_producer','task_id','other'),('wrong_events','expected_events',c['expected_events']+1),
            ('wrong_factors','expected_factor_rows',c['expected_factor_rows']+1),
            ('wrong_archive_rank','artifact','replay-rank7'),('wrong_archive_SHA','archive_sha256','0'*64),
            ('wrong_archive_size','archive_bytes',1),('wrong_original_files','original_files',[]),
            ('wrong_original_database','original_database',{}),('wrong_source_proof_bindings','source_proof_bindings',{}),
            ('wrong_terminal_binding','source_receipt_pin',{})]
        for name,key,value in contract_cases:
            bad=copy.deepcopy(c);bad[key]=value
            checks.append(rejected(lambda:m.admit_batch_source(s,t,bad,d),name))
        # Run with only portable proof copies available to the loader. Attempts to
        # read any original Mac absolute path fail in this actual positive case.
        relocated=d/'relocated-proof-control';relocated.mkdir()
        for key in c['source_proof_bindings']:
            spec=c['metadata'][key];shutil.copyfile(d/spec['name'],relocated/spec['name'])
        original_open=Path.open;opened=[]
        def guarded_open(path,*args,**kwargs):
            assert path.is_relative_to(relocated),'original absolute path was dereferenced'
            opened.append(str(path));return original_open(path,*args,**kwargs)
        with patch.object(Path,'open',guarded_open):assert m.admit_batch_source(s,t,c,relocated)==actual
        assert len(opened)==4;checks.append('relocated proof directory loads all4 files without opening any original absolute path')
        for key in c['source_proof_bindings']:
            target=relocated/c['metadata'][key]['name'];raw=target.read_bytes()
            target.write_bytes(raw+b' ')
            checks.append(rejected(lambda:m.admit_batch_source(s,t,c,relocated),'tampered_'+key))
            target.write_bytes(raw)
        bad=copy.deepcopy(c);bad['metadata']['local_materialization']['name']='../local_materialization.json'
        checks.append(rejected(lambda:m.admit_batch_source(s,t,bad,relocated),'unsafe_staged_proof_path'))
        for key,spec in c['metadata'].items():
            pin=ref(d/spec['name']);assert (pin['bytes'],pin['sha256'])==(spec['bytes'],spec['sha256'])
        checks.append('all staged metadata current full SHA checked')
        for script in ['check_once_control_and_collection.py','check_actual_storage_and_model_source.py']:
            completed=subprocess.run([sys.executable,'-B',str(d/script)],capture_output=True,text=True)
            save(d/(script+'.invocation.json'),dict(exit_code=completed.returncode,stdout=completed.stdout,stderr=completed.stderr,no_experiment_calls=True))
            assert completed.returncode==0,completed.stderr
        once=json.loads((d/'once-control-and-collection-offline-checks.json').read_bytes())
        guards=json.loads((d/'actual-storage-and-model-source-controls.json').read_bytes())
        assert once['passed']==28 and guards['actual_runner_storage_assertions']==9 and len(guards['rejected'])==6
        assert guards['all4_final_model_reference_files_full_SHA_read'] and guards['sequence'+sid+'_reference_rows']==source['factor_rows']
        assert guards['exact_decoded_file_boundary_bytes']==source['decoded_bytes']
        cp=d/f'first{sid}-complete-cache-candidate-contract.json';manifest_path=d/'candidate-stage-manifest.json';manifest=json.loads(manifest_path.read_bytes())
        proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence=sid,checks=checks,passed=len(checks),
                   candidate_contract_SHA=ref(cp)['sha256'],candidate_runner_SHA=ref(d/c['runner']['name'])['sha256'],
                   source_admission_SHA=ref(d/'batch_source_admission.py')['sha256'],local_receipt_body_AST_unchanged=True,
                   all4_proofs_load_portably_without_original_path_access=True,actual_source_provenance_only=True,
                   original_six_oracles_not_executed=True,stage_or_remote_calls=0,original_tolerances_preserved=True)
        save(d/'source-binding-offline-controls.json',proof)
        ready=dict(at=proof['at'],sequence=sid,seed=1337,events=source['events'],factor_rows=source['factor_rows'],stage_files=23,
            stage_bytes=manifest['total_bytes'],contract=ref(cp),manifest=ref(manifest_path),
            controller=ref(d/f'control_first{sid}_once.py'),collector=ref(d/f'collect_first{sid}_once.py'),
            runner=ref(d/c['runner']['name']),preflight=ref(d/f'preflight_first{sid}_complete_cache_candidate.py'),
            source_controls=ref(d/'source-binding-offline-controls.json'),once_controls=ref(d/'once-control-and-collection-offline-checks.json'),
            actual_storage_guards=ref(d/'actual-storage-and-model-source-controls.json'),own_decoded_resource_admission=ref(d/'actual-storage-and-model-source-controls.json'),
            collector_identity_controls=ref(d/'collector-identity-controls.json'),source_preparation=source_pin,
            actual_storage_collection=source['actual_storage_collection'],human_series_authority=source['human_series_authority'],
            same_once_slot=source['same_once_slot'],same_once_slot_no_additional_authority=True,stage_or_execution_attempts=0,
            serial_predecessor=source['serial_predecessor'],all_earlier_serial_prefix_retained=True,source_archive_rank=1,
            source_receipt_format='first_local_rank_original_source_materialization_collection_v1',
            original_six_numeric_oracles_and_factor_functions_unchanged=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
            physical_file_identity_bytes=source['decoded_bytes'],storage_fidelity_only_currently=True,not_Linux_or_full_numeric_acceptance=True,
            new_CPU_RAM_thread_affinity_GPU_limits=False,
            requires_before_any_stage=[source['serial_predecessor']+' and all earlier predecessors fully collected and source/model joined',
                'fresh112 resource admission with actual23 stage files and own decoded bytes plus original reserve',
                'fresh remote unused attempt check and exact existing series grant alias',
                'original frozen source/model/environment preflight before one complete attempt'],
            local_preparation_only=True,remote_unused_state_requires_fresh_prelaunch_check=True,new_numeric_run_started=False,
            new_source_transfer_started=False,new_numeric_acceptance=False,goal_complete=False,finalizer=ref(Path(__file__)))
        assert once['manifest_SHA']==ready['manifest']['sha256'] and once['controller_SHA']==ready['controller']['sha256'] and once['collector_SHA']==ready['collector']['sha256']
        out=d/'complete-entry-and-collection-preparation.json';save(out,ready);all_entries.append(ref(out));sources[sid]=(m,s,t,c,d)
        print(json.dumps(dict(sequence=sid,source_controls=len(checks),once_controls=28,storage_guards=9,ready_not_executed=True)),flush=True)
    assert list(sources)==['0068']
    cross=[]
    m,s,t,c,d=sources['0068']
    prior=PLAN/'teacher1337-rank1-portable-full-entry-preparation-20261031'
    for other in ['0022','0035','0050','0082']:
        od=prior/('sequence'+other)
        prepared=json.loads((od/'complete-entry-and-collection-preparation.json').read_bytes())
        oc=checked(prepared['contract'])
        osource=json.loads((od/'source_preparation.json').read_bytes())
        ot=json.loads((od/'source_terminal.json').read_bytes())
        om=module(od/'batch_source_admission.py','prior_admission_'+other)
        assert ref(od/'batch_source_admission.py')['sha256']==oc['reader_sources']['batch_source_admission.py']['sha256']
        assert len(om.admit_batch_source(osource,ot,oc,od))==7
        cross.append(rejected(lambda:m.admit_batch_source(osource,ot,c,d),'0068 rejects '+other))
        cross.append(rejected(lambda:om.admit_batch_source(s,t,oc,od),other+' rejects0068'))
    assert len(cross)==8
    save(HERE/'single-ready-portable-full-entry.json',dict(at=datetime.datetime.now().astimezone().isoformat(),
         preparations=all_entries,cross_sequence_rejections=cross,shared_source_archive_not_shared_sequence_identity=True,
         no_experiment_or_transfer_calls=True,new_qualified_sequences=0,goal_complete=False))

if __name__=='__main__':main()
