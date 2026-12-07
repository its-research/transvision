"""Source/data binding controls only; no model, replay, numerical or API calls."""
from pathlib import Path
import ast,copy,datetime,hashlib,json
P=Path(__file__).resolve().parent
OLD=P.parents[1]/'V2V-state-before-filter-optimization-20261027/unit5-qualified-overlay-preparation/four-card-route'
Q=P.parents[1]/'V2V-fresh-state-query-cache-candidate-20261027'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree(s):return ast.parse(s)
def assignment(t,key):return next(n for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==key for x in n.targets))
def compare(old,new,oldboot,newboot,oldcoord,newcoord):
    if isinstance(old,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='Q' for x in old.targets):
        wanted=tree('Q=Path('+repr(str(Q))+')').body[0]
        assert ast.dump(new,include_attributes=False)==ast.dump(wanted,include_attributes=False);return
    assert type(old) is type(new),(type(old),type(new))
    if isinstance(old,ast.Constant):
        if type(old.value) is int and (old.value,new.value) in [(5,6),(310,304),(39484,38754)]:return
        if type(old.value) is str:
            expected=old.value.replace('unit5','unit6').replace('unit-0005','unit-0006').replace(oldboot,newboot).replace(oldcoord,newcoord)
            assert new.value==expected,(old.value[:80],str(new.value)[:80]);return
        assert type(old.value) is type(new.value) and old.value==new.value;return
    if isinstance(old,ast.AST):
        assert old._fields==new._fields
        for key in old._fields:compare(getattr(old,key),getattr(new,key),oldboot,newboot,oldcoord,newcoord)
    elif type(old) in (list,tuple):
        assert len(old)==len(new)
        for a,b in zip(old,new):compare(a,b,oldboot,newboot,oldcoord,newcoord)
    else:assert old==new

def main():
    checks=[];oldboot=sha(OLD/'unit5-qualified-output-prefilter-bootstrap.py');newboot=sha(P/'unit6-qualified-output-prefilter-bootstrap.py');oldcoord=sha(OLD/'run_complete_unit5_six_checks.py');newcoord=sha(P/'run_complete_unit6_six_checks.py')
    names=[('run_complete_unit5_six_checks.py','run_complete_unit6_six_checks.py'),('collect_complete_unit5_candidate.py','collect_complete_unit6_candidate.py'),('collect_unit5_six_checks.py','collect_unit6_six_checks.py')]
    for a,b in names:
        compare(tree((OLD/a).read_text()),tree((P/b).read_text()),oldboot,newboot,oldcoord,newcoord);checks.append('only_unit_metadata_or_exact_source_pin_or_Q_relocation_changed:'+b)
    old=tree((OLD/'unit5-qualified-output-prefilter-bootstrap.py').read_text());new=tree((P/'unit6-qualified-output-prefilter-bootstrap.py').read_text());a=assignment(old,'PLAN');b=assignment(new,'PLAN');av=ast.literal_eval(a.value);bv=ast.literal_eval(b.value)
    assert {k for k in av if av[k]!=bv[k]}=={'unit_index','scope','user_authority'} and bv['unit_index']==6
    old.body.remove(a);new.body.remove(b);assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False);checks.append('all_bootstrap_executable_AST_equal_only_PLAN3metadata_fields_changed')
    contract=json.loads((P/'unit6-source-bound-execution-contract.json').read_bytes());assert contract['unit_index']==6 and contract['events']==304 and contract['factor_rows']==38754 and contract['bootstrap_sha256']==newboot and contract['independent_pipeline_sha256']==newcoord;checks.append('exact304event38754factor_first_only_contract_and_runtime_sources')
    assert contract['semantic_ATOL_RTOL']==[1e-8,1e-8] and contract['factor_ATOL_RTOL']==[1e-4,1e-4] and not contract['first_execution_authority_verified'] and not contract['specific_new_source_publication_authority_received'];checks.append('original_tolerance_and_held_authority_flags')
    coord=(P/'run_complete_unit6_six_checks.py').read_text();original=(OLD/'run_complete_unit5_six_checks.py').read_text()
    trials={
        'wrong_unit7':coord.replace('m.select_case(6)','m.select_case(7)',1),
        'wrong_factor_count':coord.replace('38754','38755',1),
        'wrong_event_count':coord.replace('304','305',1),
        'changed_semantic_tolerance':coord.replace('1e-8','1e-7',1),
        'changed_factor_tolerance':coord.replace('1e-4','1e-3',1),
        'removed_fresh_state_check':coord.replace("'structure','causal','fresh_state','conditional_action_search'","'structure','causal','conditional_action_search'",1),
        'unrelated_source_sha_changed':coord.replace('99336fea75795b30cb0d1fb2195cc18c67723c34bd3905f3eabe171fd97fb885','0'*64,1),
        'new_unit6_report_promoted_to_full81':coord.replace("'full81_accepted':False","'full81_accepted':True",1),
        'different_cache_directory':coord.replace(str(Q),str(Q)+'-other',1),
    }
    for name,candidate in trials.items():
        assert candidate!=coord,name
        try:compare(tree(original),tree(candidate),oldboot,newboot,oldcoord,newcoord)
        except AssertionError:checks.append('rejected:'+name)
        else:raise AssertionError('changed scope/math source accepted:'+name)
    source_inputs=json.loads(next(P.parent.glob('V2V-unit6-frozen-input-and-state-isolation-20261030T201131/source-input-and-isolation-audit.json')).read_bytes());assert source_inputs['source_level_fresh_output_and_tracker_isolation_verified'] and not source_inputs['actual_unit6_numeric_or_replay_executed'];checks.append('actual_original_inputs_and_fresh_store_source37checks_bound')
    assert not (P/'unit6-submission.json').exists();checks.append('no_task_submitted_or_execution_slot_consumed')
    out=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,check_count=len(checks),actual_model_replay_or_numeric_oracle_executed=False,remote_API_calls=0,Task_created=False,ready_to_dispatch=False,sources={b:dict(path=str(P/b),bytes=(P/b).stat().st_size,sha256=sha(P/b)) for _,b in names})
    (P/'unit6-wrapper-source-and-scope-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(controls=len(checks),numeric_execution=False,Task_created=False,ready_to_dispatch=False)))
if __name__=='__main__':main()
