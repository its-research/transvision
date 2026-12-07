"""One-shot source join with one explicitly scoped original-tolerance report rule."""
import hashlib,json,math,re,sys,copy,shutil
from pathlib import Path
from urllib.parse import urlsplit
from datetime import datetime,timezone
import requests
from clearml import Task
from clearml.backend_api.session import Session
SOURCE='6d85e7a9b9b5432aad6ecb5befb9b770'
SEQS=('0025','0033','0016','0018')
HOSTS={'10.100.34.118:8081','10.100.35.118:8081'}
STAGES=('structure','causal','fresh_state','action','runtime_raw_cache203_context','targets')
FLAGS=('all_initial_live_states_and_archived_prefix_counts_reconstructed','all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed','all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed','all_raw_probe_root_support_and_exclusive_mass_verified','all_18_features_and_signed_targets_independently_recomputed','all_probe_operations_and_charged_steps_reconstructed')
def finite_nonnegative(v):return type(v) in (int,float) and math.isfinite(v) and v>=0
def exact(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b

def compare(a,b,sid):
    a,b=copy.deepcopy(a),copy.deepcopy(b)
    for r in (a,b):
        for key in ('structure','action','targets'):
            v=r['independent_report'][key].pop('elapsed_seconds');assert finite_nonnegative(v)
    policy=dict(sequence=sid,only_extra_field='/independent_report/runtime_raw_cache203_context/max_abs_error/mean',atol=1e-8,original_reports_modified=False)
    if sid=='0025':
        ca=a['independent_report']['runtime_raw_cache203_context'];cb=b['independent_report']['runtime_raw_cache203_context']
        assert ca['atol']==ca['rtol']==cb['atol']==cb['rtol']==1e-8
        x,y=ca['max_abs_error']['mean'],cb['max_abs_error']['mean']
        assert finite_nonnegative(x) and finite_nonnegative(y)
        assert x<=1e-8 and y<=1e-8 and abs(x-y)<=1e-8
        policy.update(baseline=x,optimized=y,absolute_difference=abs(x-y),passed=True)
        # Only comparison copies are normalized. No report or source is changed.
        ca['max_abs_error']['mean']=cb['max_abs_error']['mean']=0.0
    assert exact(a,b),'unapproved non-timing difference: '+sid
    return policy

def controls():
    def fixture():return {'source':'fixed','independent_report':{'structure':{'elapsed_seconds':1.0},'action':{'elapsed_seconds':1.0},'targets':{'elapsed_seconds':1.0,'labels':1},'runtime_raw_cache203_context':{'atol':1e-8,'rtol':1e-8,'max_abs_error':{'mean':0.0,'covariance':0.0}}}}
    a=fixture();b=fixture();b['independent_report']['runtime_raw_cache203_context']['max_abs_error']['mean']=2.220446049250313e-16;compare(a,b,'0025')
    rejected=0
    for value in (-1.0,True,float('nan'),float('inf'),1.00001e-8):
        bad=fixture();bad['independent_report']['runtime_raw_cache203_context']['max_abs_error']['mean']=value
        try:compare(a,bad,'0025')
        except AssertionError:rejected+=1
    for kind in ('source','labels','covariance','tolerance','other_sequence'):
        bad=fixture();sid='0025'
        if kind=='source':bad['source']='changed'
        elif kind=='labels':bad['independent_report']['targets']['labels']=2
        elif kind=='covariance':bad['independent_report']['runtime_raw_cache203_context']['max_abs_error']['covariance']=1e-16
        elif kind=='tolerance':bad['independent_report']['runtime_raw_cache203_context']['atol']=1e-4
        else:bad=b;sid='0033'
        try:compare(a,bad,sid)
        except AssertionError:rejected+=1
    assert rejected==10
    assert a==fixture() and b['independent_report']['runtime_raw_cache203_context']['max_abs_error']['mean']!=0
    return dict(positive=1,negative=10,original_inputs_unchanged=True)

def main():
    assert sys.platform=='linux' and __debug__
    checks=controls()
    job=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher2027 original tolerance scoped comparison source join once 20261129',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
    root=Path('/clearml_agent_cache')/('teacher2027-report-join-'+job.id);assert shutil.disk_usage(root.parent).free>2*1024**3;root.mkdir()
    session=Session();host=urlsplit(session.get_files_server_host()).netloc;assert host in HOSTS
    tasks={};registrations={};proof=[]
    def task(tid,status):
        t=Task.get_task(task_id=tid);assert str(t.status)==status;tasks[tid]=(t,status);return t
    with requests.Session() as http:
        http.trust_env=False
        def read(t,key,expected=None,parse=True):
            a=t.artifacts[key];reg=(a.url,a.size,a.hash);url,size,digest=reg;uri=urlsplit(url)
            assert uri.scheme=='http' and uri.netloc in HOSTS and not(uri.query or uri.fragment)
            assert type(size)==int and 0<=size<=512*1024**2 and re.fullmatch('[a-f0-9]{64}',digest)
            if expected:assert digest==expected
            path=root/(t.id+'-'+key+'.json');h=hashlib.sha256();count=0
            with http.get(uri._replace(netloc=host).geturl(),headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,90)) as resp:
                assert resp.status_code==200
                with path.open('xb') as out:
                    for chunk in resp.iter_content(1024**2):
                        count+=len(chunk);assert count<=size;h.update(chunk);out.write(chunk)
            assert count==size and h.hexdigest()==digest
            registrations[(t.id,key)]=reg;proof.append(dict(task=t.id,key=key,bytes=size,sha256=digest,complete_eof=True))
            print(json.dumps(dict(stage='full_sha_verified',**proof[-1])),flush=True)
            return json.loads(path.read_bytes()) if parse else None
        source=task(SOURCE,'failed');assert source.data.last_worker=='ubuntu26-2:gpu4,5,6,7'
        assert hashlib.sha256(source.data.script.diff.encode()).hexdigest()=='1a96d33d6ad072bf2185fcd6510c37f7967588a28581d206f3320660e7f523cc'
        prior=task('fb5afbf2a3f04fcf83f3092a6370d93f','completed')
        prior_diff=read(prior,'field-diff','371936e69fceaa13b46c71a8a403a39c586478f734f0d9941618e8781cd1f604')
        reports={};usages={}
        for sid in SEQS:
            for v in ('baseline','optimized'):
                reports[v,sid]=read(source,f'{v}-{sid}-report');usages[v,sid]=read(source,f'{v}-{sid}-usage')
                assert usages[v,sid]['exit_code']==0
                for suffix in ('stdout','stderr'):read(source,f'{v}-{sid}-{suffix}',parse=False)
        for key in ('baseline-steps','optimized-steps','isolation-proof'):read(source,key,parse=False)
        failure=read(source,'quartet-comparison-failure')
        stage_task=task('d52f9b8235b142c3b3a5800b3420043b','completed')
        stage=read(stage_task,'quartet-stage');native=read(stage_task,'quartet-native-source-readback',stage['source_readback_sha256'])
        assert native==stage['source_readback'] and set(native['sources'])==set(SEQS)
        original=task('ee2b5167a542488e91292b7c68c47b8c','completed');receipt=read(original,'receipt','9c33cb5c4127e1a9a949c90696c4d456df3c360708528a3b28500f001157e046')
        assert receipt['task_id']==original.id==native['source_task']
        original_readback=task('c35355c6bba948168081b6c00cc35e96','completed')
        rank3=read(original_readback,'replay-rank3','c4460943177693ef4409a9f9531349ca916f643a286b5ee2eeb7b8255a210f28')
        rank0=read(original_readback,'replay-rank0','0fe7d3d3bb73fe77c2fb5a73ef19d08f4800a83921d8a1049630996dceef485c')
        rank3.update(rank0)
        specs={r['sequence_id']:r for rank in receipt['ranks'] for r in rank['sequences']}
        model=receipt['plan']['final_refit_model_sha256'];joined={}
        for sid in SEQS:
            n=native['sources'][sid];spec=specs[sid]
            assert n['complete_byte_readback'] is n['raw_eof_verified'] is n['gzip_eof_verified'] is True
            assert len(n['members'])==7 and n['members']==rank3[sid] and spec['completed'] is True
            events=spec['expected_events'];factors=spec['factor_parity']['expected_rows'];db=n['members']['sequence-0.sqlite']['sha256']
            for v in ('baseline','optimized'):
                r=reports[v,sid];s=r['independent_report'];f=r['factor_report']
                assert r['sequence_id']==sid and r['native_database_sha256']==r['collected_database_sha256']==s['database_sha256']==db
                assert all(s[k]['events']==events for k in STAGES)
                assert f['rows']==s['runtime_raw_cache203_context']['rows']==factors
                assert f['atol']==f['rtol']==1e-4 and s['runtime_raw_cache203_context']['final_model_sha256']==model
                assert s['action']['capacity_undecided_counted_as_optimal'] is False and all(s['targets'][k] is True for k in FLAGS)
                for k in ('structure','fresh_state','action','runtime_raw_cache203_context','targets'):assert s[k]['atol']==s[k]['rtol']==1e-8
                assert r['full46_accepted'] is False and r['requires_verified_source_union'] is True
            policy=compare(reports['baseline',sid],reports['optimized',sid],sid)
            joined[sid]=dict(events=events,factors=factors,labels=reports['optimized',sid]['independent_report']['targets']['labels'],native_database_sha256=db,model_sha256=model,comparison=policy,source_join_passed=True)
        for tid,(t,status) in tasks.items():
            t.reload();assert str(t.status)==status
        for (tid,key),reg in registrations.items():
            a=tasks[tid][0].artifacts[key];assert (a.url,a.size,a.hash)==reg
    result=dict(task=job.id,at=datetime.now(timezone.utc).isoformat(),source_task=SOURCE,original_failed_status_preserved=True,original_failure=failure,source_join=joined,controls=checks,full_sha_readbacks=proof,full46_accepted=False,numerical_recomputed=False,automatic_retry=False,comparison_rule='exact_non_timing_except_0025_context_mean_error_summary_both_and_delta_le_original_1e-8',derived_small_collector_files_reread=False)
    path=root/'joined.json';path.write_text(json.dumps(result,indent=2,allow_nan=False));assert job.upload_artifact('four-sequence-source-join',artifact_object=path,wait_on_upload=True,retries=0)
    print(json.dumps(dict(stage='four_sequence_source_join_passed',source_join=joined,files=len(proof),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),controls=checks)),flush=True);job.close()
if __name__=='__main__':main()
