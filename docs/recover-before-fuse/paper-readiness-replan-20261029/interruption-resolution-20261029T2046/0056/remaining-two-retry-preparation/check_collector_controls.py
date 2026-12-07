"""In-memory synthetic collector records; never persist a fake acceptance.

Exercises the actual collector and frozen report validator. No oracle is run.
"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_remaining_two_once as w


def check(runner, context, values, reports, proof, database, cache, fresh, action):
    out = w.HERE / 'SYNTHETIC-NOT-AN-EXPERIMENT'
    data, captured = {}, []
    real_ref, real_read, real_text = w.ref, w.read, Path.read_text
    def raw(path):
        value = data[str(path)]
        return value.encode() if isinstance(value,str) else json.dumps(value,sort_keys=True).encode()
    def ref(path):
        if str(path) not in data:
            return real_ref(path)
        b = raw(path)
        return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    def read(record):
        if record['path'] not in data:
            return real_read(record)
        assert ref(record['path']) == record
        return copy.deepcopy(data[record['path']])
    def put(name,value):
        data[str(out/name)] = value
        return ref(out/name)
    def text(path,*args,**kwargs):
        return raw(path).decode() if str(path) in data else real_text(path,*args,**kwargs)
    release = dict(path='/SYNTHETIC-RELEASE',bytes=0,sha256='a'*64)
    grant = dict(action=w.ACTION,release_sha256='a'*64,approved=True,attempt_limit=1,
        human_authorization={'answer':'SYNTHETIC ONLY','message_or_question_id':'CONTROL'},
        sequence_id='0056',events=188,scopes=list(w.SCOPES),semantic_ATOL_RTOL=[1e-8,1e-8],
        publish_or_transfer=False,modify_remote_tasks=False)
    data[str(w.HERE/'SYNTHETIC-authorization.json')] = grant
    auth = ref(w.HERE/'SYNTHETIC-authorization.json')
    data[str(w.HERE/'attempt-consumed.json')] = dict(release=release,output=str(out),
        authorization=auth,attempt_limit=1,automatic_retry=False)
    supervisor_command=[str(w.PYTHON),'-B',str(w.HERE/'supervise_remaining_two_once.py'),
        '--supervise','--release-sha256','a'*64]
    command=[str(w.PYTHON),'-B',str(w.HERE/'run_remaining_two_once.py'),
        '--execute','--release-sha256','a'*64]
    put('launch.json',dict(supervisor_PID=101,command=supervisor_command,release=release))
    put('supervisor-running.json',dict(PID=101,release=release))
    put('child-start.json',dict(supervisor_PID=101,child_PID=102,child_entry=real_ref(w.__file__),
        child_command=command,release=release))
    put('supervisor-terminal.json',dict(PID=101,release=release,child_exit_code=0,
        collection_required=True,automatic_retry=False))
    log=put('numeric.stdout-stderr.log','SYNTHETIC LOG ONLY\n')
    put('supervisor.stdout-stderr.log','')
    put('native-failure-stacks.txt','')
    put('process-exit.json',dict(exit_code=0,release=release,signal=None,automatic_retry=False,
        child_PID=102,child_entry=real_ref(w.__file__),child_command=command,stdout_stderr=log))
    put('execution-claim.json',dict(PID=102,release=release,authorization=auth,output=str(out),attempt_limit=1))
    supervisor_start=put('supervisor-start.json',dict(release=release,output=str(out),authorization=auth,
        supervisor=real_ref(w.HERE/'supervise_remaining_two_once.py'),child_entry=real_ref(w.__file__),
        new_scopes=list(w.SCOPES),reused_scopes=list(w.preserved.SCOPES),partial_checkpoint_resume=False))
    old_attempt=real_read(real_ref(Path(database['path']).parent/'attempt-start.json'))
    start=put('attempt-start.json',dict(release=release,pid=102,selected_sequence=context['sequence'],
        reused_reports=reports,sources=context['sources'],database=database,archive=context['archive'],
        reuse_proof=proof,new_scopes=list(w.SCOPES),numerical_tolerances=[1e-8,1e-8],
        resource_admission=old_attempt['resource_admission']))
    cache_ref=put('cache-environment-readback.json',cache)
    stages={}
    for name,value in [('fresh_state',fresh),('action',action)]:
        stages[name]=dict(wall_seconds=1,CPU_seconds=1,report=put(name+'.json',value))
    rows=[]
    for scope in w.SCOPES:
        for event in ('scope_begin','scope_end'):
            row=dict(sequence_id='0056',stage=scope,wall_seconds=1,CPU_seconds=1,progress={'event':event})
            if event=='scope_end':row['progress']['report']=stages[scope]
            rows.append(row)
    progress=put('progress.jsonl','\n'.join(json.dumps(r) for r in rows)+'\n')
    put('completion.json',dict(kind=w.ACTION,release=release,events=188,observations=context['expected_observations'],
        sequence_id='0056',database=database,original_archive=context['archive'],sources=context['sources'],
        original_source_task=context['sequence']['source_task'],reused_original_reports=reports,
        executed_scopes=list(w.SCOPES),stages=stages,all_five_report_values_passed=True,
        cross_attempt_report_join=True,original_scope_headers_unchanged=True,automatic_retry=False,
        partial_checkpoint_resume=False,target_trajectory_factor_joined=False,full46_teacher_admitted=False,
        attempt_start=start,supervisor_start=supervisor_start,cache_readback=cache_ref,progress=progress))
    baseline=copy.deepcopy(data)
    def write(path,value):
        assert path==out/'complete-cross-attempt-five-scope-readback.json'
        captured.append(value);data[str(path)]=value
    def run():
        paths=[Path(k) for k in data if Path(k).parent==out]
        with patch.object(w,'OUTPUT',out),patch.object(w,'ref',ref),patch.object(w,'read',read),\
             patch.object(w,'write',write),patch.object(w,'load_release',return_value=release),\
             patch.object(w,'active_contract',return_value=(runner,context,copy.deepcopy(values),reports,proof,database)),\
             patch.object(w,'validate_cache',return_value=None),\
             patch.object(Path,'iterdir',return_value=iter(paths)),patch.object(Path,'read_text',text),\
             patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='')):
            return w.collect(out,'a'*64)
    run();assert len(captured)==1
    checks=[{'name':'collector synthetic complete-chain positive; receipt kept in memory only','passed':True}]
    mutations=[
        ('missing supervisor terminal',lambda:dropped('supervisor-terminal.json')),
        ('unexpected supervisor failure',lambda:data.update({str(out/'supervisor-failure.json'):{}})),
        ('wrong supervisor PID',lambda:field('supervisor-running.json','PID',999)),
        ('wrong child PID',lambda:field('process-exit.json','child_PID',999)),
        ('wrong consumed authorization',lambda:data[str(w.HERE/'attempt-consumed.json')].update(authorization={})),
        ('wrong consumed output',lambda:data[str(w.HERE/'attempt-consumed.json')].update(output='/other')),
        ('changed stdout bytes',lambda:data.update({str(out/'numeric.stdout-stderr.log'):'changed'})),
        ('wrong scope digest',lambda:data[str(out/'completion.json')]['stages']['fresh_state']['report'].update(sha256='b'*64)),
        ('cross-attempt progress path',lambda:data[str(out/'completion.json')]['progress'].update(path='/other')),
        ('nonzero child exit',lambda:field('process-exit.json','exit_code',1)),
        ('missing execution claim',lambda:dropped('execution-claim.json'))]
    def dropped(name):del data[str(out/name)]
    def field(name,key,value):data[str(out/name)][key]=value
    for name,mutate in mutations:
        data.clear();data.update(copy.deepcopy(baseline));captured.clear();mutate()
        try:run()
        except (AssertionError,KeyError):
            assert not captured;checks.append({'name':'collector rejects '+name,'passed':True})
        else:raise AssertionError(name+' accepted')
    assert not out.exists()
    return checks
