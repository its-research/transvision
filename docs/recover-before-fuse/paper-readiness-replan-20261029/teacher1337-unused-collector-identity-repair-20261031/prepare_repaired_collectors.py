"""Correct unused collection identities only; preserve all execution bytes/slots."""
from pathlib import Path
from types import SimpleNamespace
import ast, copy, datetime, hashlib, json, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent

def ref(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def checked(pin):
    assert ref(pin['path'])==pin
    return json.loads(Path(pin['path']).read_bytes())

def save(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def source_nodes(text):
    main=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='main')
    out={}
    for node in main.body:
        if isinstance(node,ast.Assert) and isinstance(node.test,ast.Compare):
            n=node.test
            if isinstance(n.left,ast.Subscript) and isinstance(n.left.value,ast.Name) and n.left.value.id=='report' and isinstance(n.left.slice,ast.Constant):
                key=n.left.slice.value
                if key in ('original_database_sha256','compact_database_sha256'):
                    assert key not in out and len(n.comparators)==1 and isinstance(n.comparators[0],ast.Constant)
                    out[key]=node
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='archive':
            assert isinstance(node.value,ast.Subscript) and isinstance(node.value.slice,ast.Constant)
            assert ast.unparse(node.value.value)=='task.artifacts'
            out['artifact']=node
        if isinstance(node,ast.Assert) and ast.unparse(node.test)=="archive.hash == c['archive_sha256'] and archive.size == c['archive_bytes']":
            out['archive_registration_check']=node
    assert set(out)=={'original_database_sha256','compact_database_sha256','artifact','archive_registration_check'}
    return out

def literal_values(nodes):
    return {key:n.test.comparators[0].value if isinstance(n,ast.Assert) else n.value.slice.value
            for key,n in nodes.items() if key!='archive_registration_check'}

def exercise_actual_identity_gates(text,contract,sealed):
    nodes=source_nodes(text)
    body=[nodes[k] for k in ('original_database_sha256','compact_database_sha256','artifact','archive_registration_check')]
    code=compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'actual-collector-identity-gates','exec')
    def evidence():
        return dict(report={'original_database_sha256':contract['original_database']['sha256'],'compact_database_sha256':sealed['decoded_sha256']},
                    c=copy.deepcopy(contract),task=SimpleNamespace(artifacts={contract['artifact']:SimpleNamespace(hash=contract['archive_sha256'],size=contract['archive_bytes'])}))
    env=evidence();exec(code,env);checks=['actual collector accepts original contract/decoded proof/registered archive identity']
    cases=[('wrong_original_SHA',lambda e:e['report'].update(original_database_sha256='0'*64)),
           ('wrong_compact_SHA',lambda e:e['report'].update(compact_database_sha256='0'*64)),
           ('archive_SHA_mismatch',lambda e:setattr(e['task'].artifacts[contract['artifact']],'hash','0'*64)),
           ('archive_size_mismatch',lambda e:setattr(e['task'].artifacts[contract['artifact']],'size',1)),
           ('wrong_rank_only_available',lambda e:setattr(e['task'],'artifacts',{'wrong-rank':SimpleNamespace(hash=contract['archive_sha256'],size=contract['archive_bytes'])})),
           ('raw_compact_representation_swapped',lambda e:e['report'].update(original_database_sha256=sealed['decoded_sha256'],compact_database_sha256=contract['original_database']['sha256']))]
    for name,change in cases:
        env=evidence();change(env)
        try:exec(code,env)
        except (AssertionError,KeyError):checks.append(name+' rejected')
        else:raise AssertionError('invalid collection identity admitted: '+name)
    return checks

def main():
    op=json.loads((PLAN/'operating-plan-current.json').read_bytes());t=op['current_snapshot']['teacher1337']
    current=checked(t['current_active_sequence_attempt']['preparation'])
    assert t['current_active_sequence_attempt']['sequence']=='0016'
    cp=checked(current['contract']);folder=Path(current['contract']['path']).parent
    sealed=json.loads((folder/cp['metadata']['sealed']['name']).read_bytes())
    current_checks=exercise_actual_identity_gates(Path(current['collector']['path']).read_text(),cp,sealed)
    old_index_pin=t['unused_complete_entry_current_index'];index=checked(old_index_pin)
    assert len(index['unused_full_entry_preparations'])==12
    records=[];audit=[]
    for row in index['unused_full_entry_preparations']:
        prior=checked(row['complete_preparation']);sid=row['sequence'];src=Path(row['complete_preparation']['path']).parent
        assert prior['sequence']==sid
        for marker in ('stage-local-once-request.json','preflight-local-once-request.json','numeric-local-once-request.json'):
            assert not (src/marker).exists(),'Never repair an already-used attempt in place'
        c=checked(prior['contract']);manifest=checked(prior['manifest'])
        sealed=json.loads((src/c['metadata']['sealed']['name']).read_bytes())
        assert ref(src/c['metadata']['sealed']['name'])['sha256']==c['metadata']['sealed']['sha256']
        old_collector=Path(prior['collector']['path']).read_text();assert ref(prior['collector']['path'])==prior['collector']
        nodes=source_nodes(old_collector);found=literal_values(nodes)
        expected=dict(original_database_sha256=c['original_database']['sha256'],compact_database_sha256=sealed['decoded_sha256'],artifact=c['artifact'])
        mismatches={k:dict(before=found[k],expected=v) for k,v in expected.items() if found[k]!=v}
        audit.append(dict(sequence=sid,prior_preparation=row['complete_preparation'],collector=prior['collector'],found=found,expected=expected,mismatches=mismatches))
        if not mismatches:
            records.append(dict(sequence=sid,changed=False,preparation=row['complete_preparation'],checks=exercise_actual_identity_gates(old_collector,c,sealed)))
            continue
        dest=HERE/('sequence'+sid);dest.mkdir()
        # Only copy small existing code and metadata; the registered input manifest
        # and its original source files remain byte-identical and are not restaged.
        names={Path(prior[k]['path']).name for k in ('contract','manifest','controller','collector')}
        names.update(v['name'] for v in c['metadata'].values())
        names.update([c['runner']['name'],f'preflight_first{sid}_complete_cache_candidate.py','check_once_control_and_collection.py'])
        for name in names:
            source=src/name
            assert source.is_file() and source.stat().st_size<2*1024**2
            shutil.copyfile(source,dest/name)
        changed=old_collector
        for key,pair in mismatches.items():
            if key=='artifact':
                before=ast.get_source_segment(old_collector,nodes[key].value.slice)
                token='task.artifacts['+before+']'
                assert changed.count(token)==1
                changed=changed.replace(token,'task.artifacts['+repr(pair['expected'])+']',1)
            else:
                before=ast.get_source_segment(old_collector,nodes[key].test.comparators[0])
                token='report['+repr(key)+']=='+before
                assert changed.count(token)==1
                changed=changed.replace(token,'report['+repr(key)+']=='+repr(pair['expected']),1)
        # Prove these literal identities are the only AST differences.
        def normalized(text):
            tree=ast.parse(text)
            class RemoveIdentity(ast.NodeTransformer):
                def visit_Constant(self,node):
                    if isinstance(node.value,str) and node.value in set(found.values())|set(expected.values()):
                        return ast.copy_location(ast.Constant(value='IDENTITY_PIN'),node)
                    return node
            return ast.dump(RemoveIdentity().visit(tree),include_attributes=False)
        assert normalized(changed)==normalized(old_collector)
        collector=dest/Path(prior['collector']['path']).name
        collector.write_text(changed);compile(changed,str(collector),'exec')
        checks=exercise_actual_identity_gates(changed,c,sealed)
        for k in ('contract','manifest','controller'):
            assert (dest/Path(prior[k]['path']).name).read_bytes()==Path(prior[k]['path']).read_bytes()
        assert (dest/c['runner']['name']).read_bytes()==(src/c['runner']['name']).read_bytes()
        assert (dest/f'preflight_first{sid}_complete_cache_candidate.py').read_bytes()==(src/f'preflight_first{sid}_complete_cache_candidate.py').read_bytes()
        check=subprocess.run([sys.executable,'-B',str(dest/'check_once_control_and_collection.py')],capture_output=True,text=True)
        save(dest/'software-check-invocation.json',dict(exit_code=check.returncode,stdout=check.stdout,stderr=check.stderr,experiment_calls=0))
        assert check.returncode==0,check.stderr
        once=json.loads((dest/'once-control-and-collection-offline-checks.json').read_bytes())
        assert once['passed']==28 and once['collector_SHA']==ref(collector)['sha256']
        proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence=sid,prior_preparation=row['complete_preparation'],
            previous_collector=prior['collector'],current_collector=ref(collector),exact_identity_literal_corrections=mismatches,
            actual_collector_positive_and_tamper_cases=checks,original28_once_and_collection_guards=ref(dest/'once-control-and-collection-offline-checks.json'),
            collector_all_other_AST_unchanged=True,controller_contract_manifest_runner_preflight_byte_identical=True,
            candidate_input_paths_bytes_SHA_unchanged=True,same_once_slot=True,added_attempts=0,
            SSH_ClearML_or_model_or_numeric_calls=0,source_staging=False,current0016_untouched=True,full_numeric_acceptance=False)
        proof_path=dest/'source-identity-repair-controls.json';save(proof_path,proof)
        ready=copy.deepcopy(prior)
        ready.update(at=proof['at'],prior_preparation=row['complete_preparation'],collector=ref(collector),
            collector_source_identity_correction=ref(proof_path),
            same_once_slot_no_additional_authority=True,stage_or_execution_attempts=0,
            new_numeric_run_started=False,new_source_transfer_started=False,new_numeric_acceptance=False,
            old_candidates_preserved=True,not_Linux_or_full_numeric_acceptance=True)
        for k in ('contract','manifest','controller'):
            ready[k]=ref(dest/Path(prior[k]['path']).name)
        ready['runner']=ref(dest/c['runner']['name']);ready['preflight']=ref(dest/f'preflight_first{sid}_complete_cache_candidate.py')
        ready['once_controls']=ref(dest/'once-control-and-collection-offline-checks.json')
        ready['historical_previous_once_control_reports']={k:prior[k] for k in prior if 'once_control' in k}
        out=dest/'complete-entry-and-collection-preparation.json';save(out,ready)
        records.append(dict(sequence=sid,changed=True,preparation=ref(out),proof=ref(proof_path),checks=checks))
    assert sum(r['changed'] for r in records)==10
    save(HERE/'all12-unused-and-live0016-identity-audit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),
        original_unused_index=old_index_pin,live0016_collector=current['collector'],live0016_identity_checks=current_checks,
        all12_unused=audit,changed_unused_count=10,unchanged_unused_count=2,current0016_changed=False,
        new_execution_or_collection_attempts=0))
    save(HERE/'repaired-entries-ready.json',dict(at=datetime.datetime.now().astimezone().isoformat(),
        previous_index=old_index_pin,entries=records,unused_count=12,new_attempts=0,experiment_calls=0,
        exact_original_numerics_and_tolerances_preserved=True,full_numeric_acceptance=False))
    print(json.dumps(dict(corrected=10,unchanged=2,current0016_correct=True,guards_per_repair=35,attempts=0)))

if __name__=='__main__':main()
