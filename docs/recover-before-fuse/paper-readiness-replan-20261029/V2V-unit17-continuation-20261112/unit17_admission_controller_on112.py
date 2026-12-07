"""Wait for an idle authorized four-card group; advance unit17 once per stage.

Linux orchestration only. No retries of failed execution or evidence readback.
"""
from pathlib import Path
import ast, copy, datetime, hashlib, json, os, subprocess, sys, time

R = Path('/home/lbin/rbf-V2V-unit17-static-candidate-preparation-20261110')
P = Path('/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109')
STATE = R/'unit17-admission-controller-current.json'
USER = '继续跟进V2V单元15和16，查看生产是否完成、独立验收是否正常接续。验收通过后完成来源汇合并更新总覆盖索引，同时继续排查单元14在原预算下的修复方案，再用空闲四卡推进单元17。'
sha = lambda b: hashlib.sha256(b).hexdigest()

def save(path, value):
    with path.open('x') as f: json.dump(value, f, indent=2, ensure_ascii=False)

def state(stage, **values):
    d=dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,unit_index=17,automatic_retry=False,**values)
    pending=STATE.with_suffix('.pending');pending.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');pending.replace(STATE)
    print(json.dumps(d,ensure_ascii=False),flush=True)

def run(name, args=()):
    with (R/(name+'.execution.log')).open('x') as log:
        subprocess.run([sys.executable,'-B',str(R/name),*args],stdout=log,stderr=subprocess.STDOUT,check=True)

def source(path, expected):
    raw=path.read_bytes();assert sha(raw)==expected,path.name;return raw

def resource_function(raw, client):
    node=next(n for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.FunctionDef) and n.name=='resources')
    ns=dict(datetime=datetime,client=client)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)],type_ignores=[])),'sealed-resource-gate','exec'),ns)
    return ns['resources']

def wait_resources(gate, stage):
    while True:
        try: gate()
        except AssertionError as error:
            state(stage,reason=str(error) or 'physical_resource_gate');time.sleep(60)
        else: return

def wait_task(task_id, expected, stage):
    from clearml import Task
    while True:
        t=Task.get_task(task_id=task_id)
        assert sha(t.data.script.diff.encode())==expected
        status=str(t.status)
        state(stage,task_id=task_id,status=status,worker=t.data.to_dict().get('last_worker'))
        if status=='completed':return t
        assert status not in ('failed','stopped','closed'), 'Task terminal unsuccessful '+task_id
        time.sleep(60)

def derive(raw, replacements, integers=None, preflight_worker=None):
    old=ast.parse(raw);new=copy.deepcopy(old);integers=integers or {}
    class Transform(ast.NodeTransformer):
        def visit_Constant(self,n):
            v=n.value
            if isinstance(v,str):
                for a,b in replacements:v=v.replace(a,b)
            elif type(v) is int:v=integers.get(v,v)
            return ast.copy_location(ast.Constant(v),n)
    new=Transform().visit(new)
    if preflight_worker:
        found=0
        for n in ast.walk(new):
            if isinstance(n,ast.Assert) and 'pre.data.to_dict()' in ast.unparse(n) and 'last_worker' in ast.unparse(n):
                for c in ast.walk(n):
                    if isinstance(c,ast.Constant) and c.value=='ubuntu26-2:gpu4,5,6,7':c.value=preflight_worker;found+=1
        assert found==1
    restored=copy.deepcopy(new)
    for a,b in zip([n for n in ast.walk(restored) if isinstance(n,ast.Constant)],[n for n in ast.walk(old) if isinstance(n,ast.Constant)]):a.value=b.value
    assert ast.dump(restored)==ast.dump(old)
    out=(ast.unparse(ast.fix_missing_locations(new))+'\n').encode();compile(out,'unit17-derived','exec');return out

def prepare_science(pre, controls):
    prod=controls['production_SHA256'];package=controls['package_SHA256']
    source(R/'unit17-native-production-root-unsubmitted-candidate.py',prod)
    source(R/'unit17-derived-full-pipeline-unsubmitted-candidate.tar',package)
    report=R/'unit17-namespace-service-identity-fix-readback-once/namespace-preflight-report.json'
    d=json.loads(report.read_bytes())
    assert d['task_id']==pre.id and d['complete_original_namespace_and_candidate_source_gate_passed'] is True
    assert (d['unit_index'],d['events'],d['factor_rows'])==(17,375,48000)
    contract=json.loads((R/'bound-helper-candidate/unit17-source-bound-execution-contract-prepared.json').read_bytes())
    assert contract['original_work_cap']==65536 and contract['semantic_ATOL_RTOL']==[1e-8,1e-8] and contract['factor_ATOL_RTOL']==[1e-4,1e-4]
    pipeline=sha((R/'bound-helper-candidate/complete_unit17_pipeline_source_guarded_candidate.py').read_bytes())
    common=[(str(P),str(R)),('301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd',prod),('8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d',package),('2ad0d2fd7d04f1304cf2ff5d993c6b5af328dc52f55ddd3c814b67fa4a67f7e4',pipeline),('unit9','unit17')]
    ind=derive(source(P/'unit9_complete_independent_task_prepared_20261110.py','b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c'),common)
    ind_path=R/'unit17_complete_independent_task_prepared_20261110.py'
    with ind_path.open('xb') as f:f.write(ind)
    dispatch=derive(source(P/'dispatch_unit9_scientific_stages_prepared_20261110.py','bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af'),[
        ('b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c',sha(ind)),
        ('12e5a29665434234883c957f6e2b4a46',pre.id),
        ('e214040243d1ffce1b90453895aa99de2adc661a0e427809dc2e281c6847cd69',controls['files']['unit17_namespace_preflight_prepared.py']['sha256']),
        ('891f1143cabc62ea546aa1b3ffcfaf7d93ccc28bca6f26ff66eddf7a5463c28b',sha(report.read_bytes())),
        ('original147events','original375events'),*common],{9:17,147:375,12189:48000,1129:report.stat().st_size},pre.data.to_dict()['last_worker'])
    dp=R/'dispatch_unit17_scientific_stages_prepared_20261110.py'
    with dp.open('xb') as f:f.write(dispatch)
    ns={'__name__':'preparation_test_only','__file__':str(dp)};exec(compile(dispatch,str(dp),'exec'),ns)
    grant=dict(approved=True,explicit_user_reply=USER,scope='V2V-unit17-first-production-and-six-checks-once',unit_index=17,seed=1337,sequence_id='testoutput_CAV_data_2022-03-21-09-35-07_7',delay_us=100000,events=375,factor_rows=48000,production_entry_SHA256=prod,independent_entry_SHA256=sha(ind),package_SHA256=package,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],original_work_cap=65536,production_attempts=1,independent_attempts=1,automatic_retry=False,physical_GPUs=4,independent_requires_producer_success_and_fresh_resources=True)
    ns['check_grant'](grant)
    negatives=dict(approved=False,explicit_user_reply='',scope='unit9',unit_index=9,events=147,factor_rows=12189,production_entry_SHA256='bad',independent_entry_SHA256='bad',package_SHA256='bad',semantic_ATOL_RTOL=[1e-4,1e-4],factor_ATOL_RTOL=[1e-2,1e-2],production_attempts=2,independent_attempts=True,automatic_retry=True)
    for key,value in negatives.items():
        try:ns['check_grant'](dict(grant,**{key:value}))
        except AssertionError:pass
        else:raise AssertionError('missing rejection '+key)
    save(R/'unit17-scientific-entry-preparation-20261110.json',dict(production_SHA256=prod,independent_SHA256=sha(ind),dispatcher_SHA256=sha(dispatch),package_SHA256=package,preflight_task=pre.id,preflight_report_SHA256=sha(report.read_bytes()),preflight_report_bytes=report.stat().st_size,reverse_AST_identical=True,grant_positive=1,grant_rejections=len(negatives),scientific_execution=False))
    gp=R/'unit17-human-scientific-grant-20261110.json';save(gp,grant)
    return dp,gp,prod,sha(ind),sha(dispatch)

def main():
    assert sys.platform=='linux'
    os.environ.update(CLEARML_API_HOST='http://10.100.35.118:8008',CLEARML_FILES_HOST='http://10.100.34.118:8081')
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    controls=json.loads((R/'unit17-preparation-controls.json').read_bytes())
    save(R/'unit17-admission-controller.once.json',dict(pid=os.getpid(),controller_SHA256=sha(Path(__file__).read_bytes()),automatic_retry=False))
    raw=source(R/'dispatch_unit17_namespace_preflight_once_prepared.py',controls['files']['dispatch_unit17_namespace_preflight_once_prepared.py']['sha256'])
    gate=resource_function(raw,APIClient())
    wait_resources(gate,'waiting_idle_four_card_for_preflight')
    gp=R/'unit17-human-preflight-grant.json'
    run('dispatch_unit17_namespace_preflight_once_prepared.py',['--grant',str(gp),'--grant-SHA256',sha(gp.read_bytes())])
    pre_id=json.loads((R/'unit17-namespace-service-identity-fix-submission.json').read_bytes())['task_id']
    pre=wait_task(pre_id,controls['files']['unit17_namespace_preflight_prepared.py']['sha256'],'waiting_preflight_terminal')
    run('collect_unit17_namespace_preflight_once_prepared.py')
    dp,gp,prod,ind,dispatch_sha=prepare_science(pre,controls)
    wait_resources(gate,'waiting_idle_four_card_for_production')
    run(dp.name,['--stage','production','--grant',str(gp),'--grant-SHA256',sha(gp.read_bytes())])
    sub=json.loads((R/'unit17-production-submission.json').read_bytes());producer=Task.get_task(task_id=sub['task_id'])
    assert sha(producer.data.script.diff.encode())==prod and str(producer.status) in ('queued','in_progress','completed')
    prior_controller=P/'unit9_chain_controller_20261110.py'
    parent_claim=json.loads((P/'unit9-chain-controller.once.json').read_bytes())
    raw=source(prior_controller,parent_claim['controller_SHA256'])
    chain=derive(raw,[(str(P),str(R)),('d3a1c0f3992548e28ec09dca460e069d',producer.id),('301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd',prod),('b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c',ind),('bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af',dispatch_sha),('unit9','unit17')],{9:17,147:375,12189:48000})
    cp=R/'unit17_chain_controller_20261110.py'
    with cp.open('xb') as f:f.write(chain)
    save(R/'unit17-chain-launch.once.json',dict(producer_task_id=producer.id,controller_SHA256=sha(chain),reverse_AST_identical=True,automatic_retry=False))
    with (R/'unit17-chain-controller.log').open('x') as log:
        child=subprocess.Popen([sys.executable,'-u','-B',str(cp)],cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    save(R/'unit17-chain-controller-process.json',dict(pid=child.pid,producer_task_id=producer.id,controller_SHA256=sha(chain)))
    state('production_submitted_independent_chain_started',producer_task_id=producer.id,chain_pid=child.pid)

if __name__=='__main__':
    try:main()
    except BaseException as error:
        state('needs_attention',error_type=type(error).__name__,reason=str(error));raise
