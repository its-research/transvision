"""Offline negative controls for held authority, exact inputs and physical routing."""
from pathlib import Path
import copy,datetime,hashlib,json,subprocess,sys,types,ast
import unit6_release_gate as gate
import dispatch_unit6_once as dispatch
P=Path(__file__).resolve().parent
checks=[]
def passed(n):checks.append(n)
def rejected(n,fn):
    try:fn()
    except (AssertionError,KeyError,FileNotFoundError):passed('rejected:'+n)
    else:raise AssertionError('Unsafe candidate admitted:'+n)
def main():
    gate.sources();passed('all_original_and_release_source_pins_exact')
    good=dict(kind='direct_specific_unit6_first_publication_and_execution_once_v1',human_approved=True,question_item_id='SYNTHETIC_NON_AUTHORITATIVE_CONTROL_ONLY',actual_human_answer='SYNTHETIC_ONLY_NOT_HUMAN_AUTHORITY',release_identity_sha256=gate.sha(P/'unit6-release-identity.json'),api_destination=gate.API_DESTINATION,artifact_destination=gate.FILES_DESTINATION,unit_index=6,events=304,factor_rows=38754,bootstrap_sha256=gate.PINS['unit6-qualified-output-prefilter-bootstrap.py'],resource_probe_sha256=gate.PINS['readonly_four_gpu_resources.py'],maximum_probe_attempts=1,maximum_production_attempts=1,maximum_independent_pipeline_attempts=1,complete_six_checks_authorized=True,automatic_retry=False,unit5_retry_authorized=False,full81_acceptance_predeclared=False,teacher_modification_authorized=False)
    gate.validate_authority(good);passed('synthetic_exact_scope_not_saved_as_authority')
    for key,value in dict(human_approved=False,question_item_id='',actual_human_answer='',release_identity_sha256='0'*64,api_destination='http://other:8008',artifact_destination='http://other:8081',unit_index=5,events=303,factor_rows=38753,bootstrap_sha256='0'*64,resource_probe_sha256='0'*64,maximum_probe_attempts=2,maximum_production_attempts=2,maximum_independent_pipeline_attempts=2,complete_six_checks_authorized=False,automatic_retry=True,unit5_retry_authorized=True,full81_acceptance_predeclared=True,teacher_modification_authorized=True).items():
        a=copy.deepcopy(good);a[key]=value;rejected('authority_'+key,lambda a=a:gate.validate_authority(a))
    assert not (P/'specific-unit6-first-once-authorization.json').exists();rejected('actual_authority_absent_before_API',gate.authority)
    current=datetime.datetime.now(datetime.timezone.utc)
    ws=[dict(id=w,last_activity_time=current.isoformat(),task=None,queues=[dict(id=dispatch.QUEUE)] if w!=dispatch.WHOLE else [dict(id=dispatch.WHOLE_QUEUE)]) for w in dispatch.GROUPS]
    qs=[dict(id=q,entries=[]) for q in [dispatch.QUEUE,dispatch.WHOLE_QUEUE]]
    def mock_api(workers,queues):
        def api(service,action,body):
            assert action=='get_all' and service in ('workers','queues')
            return {'workers':workers} if service=='workers' else {'queues':queues}
        return api
    assert set(dispatch.resources(mock_api(ws,qs))['eligible_workers'])==set(dispatch.GROUPS)-{dispatch.WHOLE};passed('idle_two_four_card_groups_physical_mapping')
    x=copy.deepcopy(ws);next(w for w in x if w['id']==dispatch.WHOLE)['task']={'id':'existing8'}
    rejected('whole8_reserves_both4',lambda:dispatch.resources(mock_api(x,qs)))
    x=copy.deepcopy(ws);x[0]['task']={'id':'existing4'}
    assert dispatch.resources(mock_api(x,qs))['eligible_workers']==['ubuntu26-2:gpu4,5,6,7'];passed('front4_busy_rear4_only')
    for name,transform in [('stale',lambda x:x[0].update(last_activity_time=(current-datetime.timedelta(seconds=91)).isoformat())),('future',lambda x:x[0].update(last_activity_time=(current+datetime.timedelta(seconds=300)).isoformat())),('unknown_consumer',lambda x:x.append(dict(id='foreign',queues=[dict(id=dispatch.QUEUE)],task=None))),('missing_whole',lambda x:x.pop())]:
        x=copy.deepcopy(ws);transform(x);rejected(name,lambda x=x:dispatch.resources(mock_api(x,qs)))
    x=copy.deepcopy(qs);x[1]['entries']=[{'task':'existing'}];rejected('whole8_queue_entry',lambda:dispatch.resources(mock_api(ws,x)))
    dispatch.original_predecessor();passed('five_original_completed_units_receipt_full_SHA')
    # Running the actual entry with no grant must fail before it can import ClearML.
    result=subprocess.run([sys.executable,'-B',str(P/'dispatch_unit6_once.py'),'--stage','probe','--execute-authorized-once'],capture_output=True,text=True)
    assert result.returncode!=0 and 'specific-unit6-first-once-authorization.json' in result.stderr
    assert 'No module named' not in result.stderr;passed('actual_entry_missing_grant_fails_before_ClearML_import')
    old=P.parents[1]/'V2V-state-before-filter-optimization-20261027/unit5-qualified-overlay-preparation/four-card-route/complete_unit5_pipeline_once.py'
    oldtree=ast.parse(old.read_text());newtree=ast.parse((P/'complete_unit6_pipeline_once.py').read_text())
    func=lambda t,n:next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
    for name in ['run','qualified_numeric_runtime','args_as_text']:
        assert ast.dump(func(oldtree,name),include_attributes=False)==ast.dump(func(newtree,name),include_attributes=False);passed('original_child_execution_and_numeric_runtime_AST:'+name)
    assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='sleep' for x in ast.walk(newtree));passed('terminal_only_no_remote_polling_loop')
    for name in ['probe-execution-once.json','production-execution-once.json','unit6-submission.json','readonly-four-card-resource-probe-submission.json','complete-unit6-authorized-pipeline-runtime-route.once.json']:
        assert not (P/name).exists()
    passed('no_attempt_claim_or_Task_created')
    result=dict(at=gate.now(),checks=checks,count=len(checks),synthetic_positive_authority_never_saved=True,API_calls=0,model_or_replay_or_numeric_executed=False,task_created=False)
    (P/'unit6-release-offline-controls.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))
if __name__=='__main__':main()
