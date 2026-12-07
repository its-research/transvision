"""Read-only acceptance of the paired control's complete saved evidence.

Does not import the experimental controller or execute any numeric oracle.
Rehashes original sources/archive/working input and every label-result digest.
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import os
import tarfile

BASE=Path('/Volumes/Data/test/recover-before-fuse')
ARCHIVE_SHA='74e32853cf9510d958461b2793e19df98881b9daf261d961843b0d78f4799c36'
DB_SHA='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
ENTRY_SHA='bae672d768bdb1d0eee08deef611808c86c18a063356e8e5758e206e90481428'
REFERENCE=BASE/'teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'
REFERENCE_SHA='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_bytes())
def ref(path):
    path=Path(path)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    assert out.is_absolute() and out.is_relative_to(BASE)
    target=out/'independent-paired-readback.json';assert not target.exists()
    assert not list(out.glob('*failure.json'))
    entry=Path(__file__).with_name('compare_once.py');assert sha(entry)==ENTRY_SHA
    attempt=read(out/'attempt.json');assert attempt['entry_SHA']==ENTRY_SHA
    assert attempt['scope']=='approved once local full0087 numeric-only-lexical-cache paired qualification'
    assert attempt['expected_events']==20 and attempt['expected_labels_per_phase']==17307
    assert attempt['semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert not attempt['source_publication'] and not attempt['remote_execution']
    proof=read(out/'source-preflight.json');archive=Path(proof['archive'])
    assert sha(archive)==ARCHIVE_SHA==proof['archive_SHA']
    actual_members={}
    with tarfile.open(archive,'r:gz') as tar:
        for m in tar.getmembers():
            if m.isdir():continue
            assert m.isfile() and m.name not in actual_members
            h=hashlib.sha256();n=0
            with tar.extractfile(m) as f:
                for block in iter(lambda:f.read(4*1024**2),b''):h.update(block);n+=len(block)
            actual_members[m.name]=dict(bytes=n,sha256=h.hexdigest())
    assert actual_members==proof['members'] and len(actual_members)==7
    assert actual_members['rank-3/0087/sequence-0.sqlite']==dict(bytes=104509440,sha256=DB_SHA)
    assert sha(out/'original0087.sqlite')==DB_SHA
    assert (out/'original0087.sqlite').stat().st_size==104509440
    assert not any(Path(str(out/'original0087.sqlite')+s).exists() for s in ['-wal','-shm','-journal'])
    for path,digest in proof['frozen_sources'].items():assert sha(path)==digest
    assert sha(REFERENCE)==REFERENCE_SHA;historical=read(REFERENCE)
    complete=read(out/'complete-paired-control.json');phases={}
    for arm in ['baseline','candidate']:
        assert read(out/(arm+'-exit.json'))['exit_code']==0
        start=read(out/(arm+'-start.json'));assert start['entry_sha256']==ENTRY_SHA
        assert start['original_sources']==proof['frozen_sources']
    for phase in ['numeric','trajectory']:
        reports={arm:read(out/(arm+'-'+phase+'-result.json')) for arm in ['baseline','candidate']}
        a,b=reports['baseline'],reports['candidate']
        paths=[out/(arm+'-'+phase+'-label-digests.bin') for arm in ['baseline','candidate']]
        with paths[0].open('rb') as x,paths[1].open('rb') as y:
            for _ in range(17307):
                first,second=x.read(32),y.read(32)
                assert len(first)==len(second)==32 and first==second
            assert x.read(1)==y.read(1)==b''
        for arm,r,path in zip(['baseline','candidate'],[a,b],paths):
            assert path.stat().st_size==r['per_label_digest_bytes']==17307*32
            assert sha(path)==r['per_label_digest_sha256']
            assert r['mode']==arm and r['phase']==phase
            assert r['events']==20 and r['labels']==17307
            before=read(out/(arm+'-'+phase+'-returned-before-summary-check.json'))
            assert before['frozen_result']==r['frozen_result'] and before['full_original_oracle_returned']
            assert before['timings']==r['timings'] and before['structural']==r['structural']
            assert {k:v for k,v in r['frozen_result'].items() if k not in ['elapsed_seconds','max_abs_error']}=={
                k:v for k,v in historical[phase].items() if k not in ['elapsed_seconds','max_abs_error']}
            assert r['frozen_result']['atol']==r['frozen_result']['rtol']==1e-8
            assert r['timing_rows_are_inclusive_and_must_not_be_added']
            t=r['structural']['trees'];assert t['tree_verifications_started']==t['tree_verifications_completed']
            p=r['structural']['proof'];assert p['reverse_transform_full_AST_equals_original']
            assert p['original_assert_count']==p['candidate_assert_count']==12
            assert not r['full46_qualified'] and not r['running_tasks_modified']
        assert a['structural']['trees']==b['structural']['trees']
        assert a['structural']['proof']==b['structural']['proof']
        assert a['structural']['lexical_proof']==b['structural']['lexical_proof']
        assert a['structural']['lexical_cache_stats'] is None
        cache=b['structural']['lexical_cache_stats']
        assert cache['lexical_decoding_cached'] and not cache['numeric_results_cached'] and not cache['tree_validation_cached']
        assert cache['maxsize']==65536 and cache['hits']>=0
        assert a['structural']['lexical_cache_enabled'] is False
        assert b['structural']['lexical_cache_enabled'] is (phase == 'numeric')
        if phase == 'trajectory':
            assert cache['hits'] == cache['misses'] == cache['currsize'] == 0
        else:
            assert cache['misses'] > 0
        assert a['structural']['phase'] == b['structural']['phase'] == phase
        assert b['structural']['lexical_proof']['reverse_transform_full_AST_equals_original']
        assert {k:v for k,v in a['frozen_result'].items() if k!='elapsed_seconds'}=={k:v for k,v in b['frozen_result'].items() if k!='elapsed_seconds'}
        v=complete['phases'][phase]
        assert v['digest_SHA']==sha(paths[0])==sha(paths[1])
        assert v['baseline_wall_seconds']==a['wall_seconds'] and v['candidate_wall_seconds']==b['wall_seconds']
        assert v['observed_wall_reduction_fraction']==1-b['wall_seconds']/a['wall_seconds']
        phases[phase]=dict(events=20,labels=17307,label_result_digest_bytes=17307*32,
            all_label_result_digests_byte_equal=True,all_frozen_summary_values_equal_except_elapsed=True,
            baseline_wall_seconds=a['wall_seconds'],candidate_wall_seconds=b['wall_seconds'],
            baseline_CPU_seconds=a['CPU_seconds'],candidate_CPU_seconds=b['CPU_seconds'],
            observed_wall_reduction_fraction=v['observed_wall_reduction_fraction'],
            structural=b['structural'],baseline_profile=a['timings'],candidate_profile=b['timings'])
    total_a=sum(x['baseline_wall_seconds'] for x in phases.values())
    total_b=sum(x['candidate_wall_seconds'] for x in phases.values())
    assert complete['full_two_phase_baseline_wall_seconds']==total_a
    assert complete['full_two_phase_candidate_wall_seconds']==total_b
    assert complete['observed_two_phase_wall_reduction_fraction']==1-total_b/total_a
    assert not complete['Linux_same_environment_qualification_complete']
    assert not complete['four_live_large_sequences_bottleneck_proven']
    assert complete['new_scientifically_qualified_sequences']==0 and not complete['full46_qualified']
    evidence=[ref(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='original0087.sqlite']
    report=dict(at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        checker=ref(__file__),original_archive_SHA=ARCHIVE_SHA,original_database_SHA=DB_SHA,
        all_seven_source_members_fully_SHA_verified=True,all_control_artifacts_fully_SHA_verified=True,
        evidence=evidence,phases=phases,
        two_phase_baseline_wall_seconds=total_a,two_phase_candidate_wall_seconds=total_b,
        observed_two_phase_wall_reduction_fraction=1-total_b/total_a,
        semantic_ATOL_RTOL=[1e-8,1e-8],numeric_functions_recomputed_for_every_candidate=True,
        two_phases_are_same_20_events_not_40_distinct_events=True,
        original_model_factors_not_rerun_and_existing_442_row_qualification_preserved=True,
        source_bound_local_optimization_control_qualified=True,
        same_resource_isolated_three_repeat_benchmark=False,
        Linux_or_current_large_sequence_qualification=False,
        new_scientifically_qualified_sequences=0,full46_accepted=False,running_tasks_changed=False)
    with target.open('x') as f:json.dump(report,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(report=str(target),sha256=sha(target),phases={k:{key:v[key] for key in [
        'baseline_wall_seconds','candidate_wall_seconds','observed_wall_reduction_fraction']} for k,v in phases.items()},
        observed_total_wall_reduction_fraction=report['observed_two_phase_wall_reduction_fraction'])))


if __name__=='__main__':main()
