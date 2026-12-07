"""Join the fixed 3407/0001/000227 witness to an actual failed off prefix.

Read-only source binding, not a rerun, full ablation, physical-causality
certificate or same-resource comparison. The off DB lives only in memory.
"""
from pathlib import Path
import datetime
import hashlib
import json
import math
import sqlite3
import struct
import tarfile

BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
OFF = DOC / 'recovery-off-3407-failed-output-readback-20261011'
F_CASE = DOC / 'F-real-case-algorithmic-vs-physical-scope-20261027/existing-real-case-requirement-and-claim-scope.json'
MAIN = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank1-unpack/rank-1/0001/sequence-0.sqlite'
MAIN_PLAN = MAIN.parent / 'plan.json'
MAIN_REPORT = BASE / 'artifacts/rbf-final-forest-seed3407-after-prefetch-continuation-v1-20261005/independent-acceptance/sequence-12.json'
WITNESS = BASE / 'seed3407-protocol-eligible-witness-0001-16-20261025/independent-frontier-to-output-witness.json'
SAME_STATE = BASE / 'seed3407-protocol-eligible-witness-0001-16-20261025/same-state-branch-comparison/independent-same-state-output-comparison.json'
ARCHIVE = OFF / 'replay-rank1.tar.gz'
OUT = Path(__file__).resolve().parent / 'fixed3407-executed-off-prefix-source-join.json'

MAIN_DB_SHA = '90e1a0f12a527d4e154e7510fbd3eb9f1e4074e61ed760f066cf065786b16e16'
OFF_DB_SHA = '7dd42a21607def3753f2d39df3de7a14e7fdf0062f48c86f0b24307858f335e7'
PINS = {F_CASE:'fc88a31f264dade24bce94519f7e9a6a9baedd8c33e35714d62a02fd1082d0e3',
        MAIN:'90e1a0f12a527d4e154e7510fbd3eb9f1e4074e61ed760f066cf065786b16e16',
        MAIN_PLAN:'5f47c66873aa98648e36a8daec10e583a8440b8c827474786f4518802c21dd5e',
        MAIN_REPORT:'cbe8a95d12cb37f9f9480dc4ef77e3919d42451d04e234e307e52d4575a10b60',
        WITNESS:'14bfc97c6bbab52977ad9b50d3a5030154d86d3840727620faa905283c909022',
        SAME_STATE:'5da5f38630f061d648be837a04132808ff1e6bb939fb932f3a93b0e054cd2591',
        ARCHIVE:'e680b5b1517d28a3adb77614dfd86918011fdad51e7f7ea81e41748747b37a56',
        OFF/'registered-byte-readback.json':'4d98cf6b75bd36f8505abe411505d9f6d1ca3156ef860118b24dcf1a8bc2c23e',
        OFF/'memory-database-integrity-event-reconciliation.json':'61e1c4213e1d671030622695207708c97d491eed7e22847b208eaba8871e3a29',
        OFF/'main-off-plan-source-comparison.json':'aacc2198f6ef1cff13925c28aea8816474441104151e0666bd8ff5bed0945d96',
        OFF/'main-off-common-source-diff-review.json':'8b15e07ee822907384b737641b0167117b2fd7e14a28a7d16f9b5426fcffcde5',
        OFF/'main-plan-archive-byte-binding.json':'02450efd0aa623afe2545a8a18820639c51f50e644a735e15d65a95a64fe95e9',
        OFF/'restricted-structure-prefix-summary.json':'ce387836a8ca1f3bb79a2fede5f17ba50021df7b185f6daf3ee2b17d44aed6af',
        OFF/'restricted-action-prefix-summary.json':'d9fe8abfe4afdf8bb5806a5edc621e4678221948bf0f2493d6dbc74a3f07b28f',
        OFF/'fresh-state-prefix-summary.json':'4430d05b2058395c59361448177f8c2b6763dd01dca1fe1cfd8a6c1f1d3267ee',
        OFF/'cache203-prefix-rank1.json':'4e4a791a05bd945c6ae68df3412fca1892e2229ee79ed3a22871bedd72db7ff1',
        OFF/'main-prefix-recovery-provenance-and-geometric-events.json':'b03dc75662f4fe8632b10b9adfdfec7eb9df038fbf380e23bac8fc1f7916f382',
        OFF/'sealed-prefix-GT-geometric-comparison.json':'2875608ca81c5244d3f84d6a253a295bbd88beb3e5dfd986c715b6aba8545050'}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda:f.read(4*1024**2),b''):h.update(raw)
    return h.hexdigest()


def typed(value):
    if value is None:return b'n'
    if type(value) is int:return b'i'+str(value).encode()
    if type(value) is float:
        assert math.isfinite(value)
        return b'f'+struct.pack('>d',value)
    if type(value) is str:return b's'+value.encode('utf-8')
    if type(value) is bytes:return b'b'+value
    raise TypeError(type(value))


def compare_rows(a,b,table,n):
    assert list(a.execute('PRAGMA table_info('+table+')')) == list(b.execute('PRAGMA table_info('+table+')'))
    order='i' if table=='observations' else 'i,p'
    left=a.execute('SELECT * FROM '+table+' WHERE i<? ORDER BY '+order,(n,))
    right=b.execute('SELECT * FROM '+table+' WHERE i<? ORDER BY '+order,(n,))
    digest=hashlib.sha256();count=0
    while True:
        x,y=left.fetchone(),right.fetchone()
        assert (x is None)==(y is None)
        if x is None:break
        assert len(x)==len(y)
        for u,v in zip(x,y):
            bu,bv=typed(u),typed(v)
            assert bu==bv
            digest.update(len(bu).to_bytes(8,'big'));digest.update(bu)
        count+=1
    return count,digest.hexdigest()


def main():
    assert not OUT.exists()
    assert not any(p.is_symlink() for p in (MAIN,*MAIN.parents,ARCHIVE,*ARCHIVE.parents))
    assert not any(Path(str(MAIN)+s).exists() for s in ('-wal','-shm','-journal'))
    for path,expected in PINS.items():assert sha(path)==expected,str(path)
    fixed=json.loads(F_CASE.read_bytes());case=next(x for x in fixed['cases'] if x['seed']==3407)
    assert (case['sequence'],case['current_event'],case['previous_event'],case['component'],case['selected_handle']) == ('0001','original-paired-train-v1:0001:000227','original-paired-train-v1:0001:000226',60,2831)
    assert case['prior_frontier_cover_count']==1 and case['old_output_and_active_class_absence_verified']
    registered=json.loads((OFF/'registered-byte-readback.json').read_bytes())
    registered_rank=next(x for x in registered['artifacts'] if x['key']=='replay-rank1')
    assert registered['status']=='failed' and registered_rank['sha256']==PINS[ARCHIVE] and registered_rank['bytes']==ARCHIVE.stat().st_size==62322510
    plan_pair=json.loads((OFF/'main-off-plan-source-comparison.json').read_bytes())
    bound=next(x for x in plan_pair['results'] if x['sequence']=='0001')
    assert bound['main_plan_sha256']==PINS[MAIN_PLAN] and bound['cache_schedule_model_and_scorer_signature_equal']
    archive_binding=next(x for x in json.loads((OFF/'main-plan-archive-byte-binding.json').read_bytes())['results'] if x['sequence']=='0001')
    assert archive_binding['plan_sha256']==PINS[MAIN_PLAN] and archive_binding['local_plan_bytes_match_archive_member']
    main_plan=json.loads(MAIN_PLAN.read_bytes())
    main=sqlite3.connect(MAIN.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        with tarfile.open(ARCHIVE,'r:gz') as tar:
            members={x.name:x for x in tar.getmembers()}
            off_plan_bytes=tar.extractfile(members['rank-1/0001/plan.json']).read()
            assert hashlib.sha256(off_plan_bytes).hexdigest()==bound['off_plan_sha256']=='efbd7ea14dbf945b1fb335902a3a7fe58c944688afa50092236bde1cfcb21839'
            off_plan=json.loads(off_plan_bytes)
            for key in ('cache_sha256','events_sha256','expected_events','expected_sequences','fixture','kind','model_binding','protocol','scorer_signature'):
                assert main_plan[key]==off_plan[key],key
            assert main_plan['expected_sequences']==['0001'] and main_plan['expected_events']==183
            main_config=json.loads(json.dumps(main_plan['configuration']))
            off_config=json.loads(json.dumps(off_plan['configuration']))
            assert main_config.pop('backend')=='exclusive_root_partition_regions_v1'
            assert off_config.pop('backend')=='exclusive_event_boundary_recovery_off_v1'
            assert off_config['limits'].pop('recovery_off_version')==1
            assert main_config==off_config, 'unexpected non-treatment config difference'
            raw=tar.extractfile(members['rank-1/0001/sequence-0.sqlite']).read()
            assert len(raw)==202440704 and hashlib.sha256(raw).hexdigest()==OFF_DB_SHA
            off=sqlite3.connect(':memory:');off.deserialize(raw);off.execute('PRAGMA query_only=ON');del raw
            try:
                assert off.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                assert off.execute('SELECT count(*) FROM events').fetchone()[0]==114
                for name,col in [('predictions.jsonl','prediction'),('audit.jsonl','audit')]:
                    lines=tar.extractfile(members['rank-1/0001/'+name]).read().splitlines()
                    stored=list(off.execute('SELECT '+col+' FROM events ORDER BY ordinal'))
                    assert len(lines)==len(stored)==114
                    assert all(bytes(v[0])==line for v,line in zip(stored,lines))
                off_meta={k:json.loads(v) for k,v in off.execute('SELECT k,v FROM meta')}
                main_meta={k:json.loads(v) for k,v in main.execute('SELECT k,v FROM meta')}
                mc=json.loads(json.dumps(main_meta['config']));oc=json.loads(json.dumps(off_meta['config']))
                assert oc.pop('recovery_off_version')==1 and mc==oc
                pairs=[]
                for ordinal in range(17):
                    a=main.execute('SELECT event_id,request,prediction,audit FROM events WHERE ordinal=?',(ordinal,)).fetchone()
                    b=off.execute('SELECT event_id,request,prediction,audit FROM events WHERE ordinal=?',(ordinal,)).fetchone()
                    assert a and b and a[0]==b[0]
                    pa,pb,aa,ab=(json.loads(v) for v in (a[2],b[2],a[3],b[3]))
                    assert pa['frame_id']==pb['frame_id']
                    assert all(pa[k]==pb[k] for k in ('decision_timestamp_us','box_reference_timestamp_us'))
                    assert aa['observation_count']==ab['observation_count'] and aa['factor_rows_sha256']==ab['factor_rows_sha256']
                    budgets=('expansion_budget','search_budget','action_search_budget')
                    assert [aa[k] for k in budgets]==[ab[k] for k in budgets]==[256,256,4096]
                    assert ab['recovery_enabled'] is False and ab['recovery_policy']=='prune_to_previous_commit_active_union_output'
                    pairs.append({'ordinal':ordinal,'event_id':a[0],'frame_id':pa['frame_id'],
                                  'decision_timestamp_us':pa['decision_timestamp_us'],
                                  'observation_count':aa['observation_count'],
                                  'factor_rows_sha256':aa['factor_rows_sha256'],
                                  'event_request_digest_same':a[1]==b[1],
                                  'prediction_bytes_equal':bytes(a[2])==bytes(b[2]),
                                  'main_prediction_sha256':hashlib.sha256(a[2]).hexdigest(),
                                  'off_prediction_sha256':hashlib.sha256(b[2]).hexdigest(),
                                  'main_prediction_commit':pa['commit_sha256'],'off_prediction_commit':pb['commit_sha256']})
                assert pairs[16]['event_id']==case['current_event'] and pairs[15]['event_id']==case['previous_event']
                assert next(x['ordinal'] for x in pairs if not x['prediction_bytes_equal'])==2
                assert pairs[16]['observation_count']==607 and not pairs[16]['event_request_digest_same']
                obs_count,obs_hash=compare_rows(main,off,'observations',607)
                factor_count,factor_hash=compare_rows(main,off,'potentials',607)
                assert obs_count==607 and factor_count==4640
                main_audit=json.loads(main.execute('SELECT audit FROM events WHERE ordinal=16').fetchone()[0])
                component=next(x for x in main_audit['components'] if x['component']==60)
                assert component['output_handle']==2831
            finally:off.close()
    finally:main.close()
    for fname in ('restricted-structure-prefix-summary.json','restricted-action-prefix-summary.json','fresh-state-prefix-summary.json'):
        row=next(x for x in json.loads((OFF/fname).read_bytes())['ranks'] if x['rank']==1)
        assert row['status']=='passed' and row['result']['database_sha256']==OFF_DB_SHA and row['result']['events']==114
    cache203=json.loads((OFF/'cache203-prefix-rank1.json').read_bytes())
    assert cache203['status']=='passed' and cache203['result']['database_sha256']==OFF_DB_SHA and cache203['result']['events']==114
    provenance=json.loads((OFF/'main-prefix-recovery-provenance-and-geometric-events.json').read_bytes())
    rank=next(x for x in provenance['results'] if x['sequence']=='0001')
    recovery=next(x for x in rank['prefix_output_class_recovery_records'] if x['recovery']['event_ordinal']==16)
    assert rank['main_database_sha256']==MAIN_DB_SHA and rank['independent_report_sha256']==PINS[MAIN_REPORT]
    assert recovery['frame']=='000227' and recovery['recovery']['current_component']==60
    assert recovery['recovery']['output_handle']==2831 and not recovery['recovery']['previously_discovered']
    geometry=json.loads((OFF/'sealed-prefix-GT-geometric-comparison.json').read_bytes())
    gseq=next(x for x in geometry['results'] if x['sequence']=='0001')
    geo=next(x for x in gseq['events'] if x['event']==16)
    assert geo['frame']=='000227' and geo['main']['matched']==geo['off']['matched']==3
    assert (geo['main']['unmatched_predictions'],geo['off']['unmatched_predictions'])==(16,17)
    assert (geo['main']['unmatched_GT'],geo['off']['unmatched_GT'])==(3,3)
    for path,expected in PINS.items():assert sha(path)==expected,str(path)
    result={'at':datetime.datetime.now().astimezone().isoformat(),
            'kind':'one_fixed_train_case_source_join_to_existing_executed_failed_off_prefix',
            'entry_sha256':sha(Path(__file__)),'source_sha256':{str(p):s for p,s in PINS.items()},
            'seed':3407,'sequence':'0001','event':16,'frame':'000227','component':60,'main_output_handle':2831,
            'off_task':'7cd0fdee614e4c92965438a159280d61','off_task_status':'failed',
            'off_visible_sealed_events':114,'off_planned_events':183,'off_archived_sqlite_sha256':OFF_DB_SHA,
            'all_114_off_prediction_and_audit_lines_equal_committed_sqlite_bytes':True,
            'actual_main_and_off_plan_common_cache_events_model_protocol_scorer':True,
            'plan_configuration_differences':['backend','limits/recovery_off_version'],
            'database_config_difference':['recovery_off_version'],
            'source_differences_scope':'Two off-only modules and two shared progress/logging files differ; timing and crash interaction not ruled out.',
            'events_0_through_16_source_paired':pairs,'target_observation_rows_equal':obs_count,
            'target_observation_typed_sha256':obs_hash,'target_factor_rows_equal':factor_count,
            'target_factor_typed_sha256':factor_hash,
            'raw_rows_and_float64_bit_representations_equal':True,
            'original_search_expansion_action_budgets':[256,256,4096],
            'main_frontier_to_output_witness_previously_independently_verified':True,
            'prior_same_state_conditional_control_reused_not_executed_off':True,
            'first_prediction_divergence_ordinal':2,'prediction_already_diverged_before_target':True,
            'request_digest_equality_not_claimed':True,
            'off_prefix_restricted_structure_action_fresh_state_and_cache203_reports_passed':True,
            'target_existing_geometric_diagnostic':{'scope':geometry['scope'],'main':geo['main'],'off':geo['off']},
            'no_same_state_or_isolated_current_event_intervention_claim':True,
            'no_formal_FP_FN_identity_or_recovery_benefit_claim':True,
            'same_resource_hardware_equivalence_unproven':True,'full_ablation_accepted':False,
            'full_F_or_A_K_accepted':False,'new_model_or_replay_execution':False,'existing_tasks_modified':False}
    with OUT.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'evidence':str(OUT),'sha256':sha(OUT),'events_paired':len(pairs),
                      'observation_rows':obs_count,'factor_rows':factor_count,
                      'first_prediction_divergence':2}))


if __name__=='__main__':main()
