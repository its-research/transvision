"""Actual bounded pipeline plus durable ETA and independent extension assessment."""
import io,json,hashlib,tempfile,time
from pathlib import Path
from check_bounded_rank_pipeline import fixture
from bounded_rank_transport_progress_candidate import consume_rank
from rank_durable_eta_observer_candidate import RankETAObserver
from durable_eta_log_candidate import read_verified
from conditional_eta_extension_candidate import assess
HERE=Path(__file__).resolve().parent

def main():
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        for case in ('valid','bad-factor'):
            raw,inputs=fixture(root/(case+'-source'),.01 if case=='bad-factor' else 0.)
            log=root/(case+'.jsonl');observer=RankETAObserver(log,attempt_id=case,max_bytes=1048576)
            failed=False
            extractor=HERE.parent/'teacher-storage-candidate-20261014/stream_archive.py'
            verifier=HERE/'verify_original_forest_rank_progress_candidate.py'
            try:
                result=consume_rank(io.BytesIO(raw),root/(case+'-scratch'),archive_bytes=len(raw),archive_sha256=hashlib.sha256(raw).hexdigest(),max_unpacked_bytes=1048576,max_members=20,free_reserve_bytes=0,extractor_path=extractor,extractor_sha256=hashlib.sha256(extractor.read_bytes()).hexdigest(),verifier_path=verifier,verifier_sha256=hashlib.sha256(verifier.read_bytes()).hexdigest(),report_path=root/(case+'-verification.json'),observer=observer,**inputs)
            except AssertionError:
                failed=True;assert case=='bad-factor'
            finally:observer.close(failed=failed)
            rows,head=read_verified(log,attempt_id=case,max_bytes=1048576)
            assessment=assess(rows,now=time.time(),max_log_age_seconds=120,allow_unknown_eta=True)
            if failed:
                assert (root/(case+'-scratch')).exists()
                assert assessment['reason']=='stage_failed'
            else:
                assert result.exists() and not (root/(case+'-scratch')).exists()
                assert assessment['reason']=='no_active_stage_completion_requires_terminal_check'
                assert any(r['stage']=='factors:0000' and r['completed']==1 and r['outcome']=='completed' for r in rows)
            results.append({'case':case,'durable_records':head['sequence'],'assessment':assessment['reason']})
        log=root/'unknown.jsonl';observer=RankETAObserver(log,attempt_id='unknown',max_bytes=1048576,interval_seconds=.01)
        observer({'stage':'sqlite_scan','completed':0,'unit':'sqlite_vm_instructions_lower_bound'})
        observer({'stage':'sqlite_scan','completed':100000,'unit':'sqlite_vm_instructions_lower_bound'})
        time.sleep(.045)
        rows,head=read_verified(log,attempt_id='unknown',max_bytes=1048576)
        assert len(rows)>=2 and all(r['completed']==100000 for r in rows[1:])
        assert rows[-1]['seconds_since_actual_progress']>0
        assert rows[-1]['eta_seconds'] is None and rows[-1]['eta_unknown_reason']=='work_total_unknown'
        result=assess(rows,now=time.time(),max_log_age_seconds=120,allow_unknown_eta=True)
        assert result['extension_evidence_satisfied'] is True
        observer({'stage':'sqlite_scan','completed':100000,'unit':'sqlite_vm_instructions_lower_bound','outcome':'completed'})
        observer.close();results.append({'case':'periodic_unknown_ETA','no_fabricated_work_increment':True,'assessment':result['reason']})
    print(json.dumps({'controls':results,'scientific_acceptance':False,'real_archive_processed':False}))
if __name__=='__main__':main()
