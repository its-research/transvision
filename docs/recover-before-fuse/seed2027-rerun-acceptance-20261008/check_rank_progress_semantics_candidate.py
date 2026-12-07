"""Same full synthetic verifier controls with observer enabled and disabled."""
import json,tempfile,sqlite3
from pathlib import Path
from check_bounded_rank_pipeline import fixture
import verify_original_forest_rank_v2_candidate as baseline
import verify_original_forest_rank_progress_candidate as candidate

def main():
    controls=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        for case in ('valid','integrity-progress','bad-factor','orphan-factor','ordinal-gap'):
            directory=root/case
            _,inputs=fixture(directory,.01 if case=='bad-factor' else 0.)
            dbpath=directory/'rank-0/0000/sequence-0.sqlite'
            with sqlite3.connect(dbpath) as db:
                if case=='integrity-progress':
                    db.execute('CREATE TABLE padding(value TEXT)')
                    db.executemany('INSERT INTO padding VALUES(?)',(('x'*20,) for _ in range(50000)))
                if case=='orphan-factor':db.execute('INSERT INTO potentials VALUES(99,-1,0)')
                if case=='ordinal-gap':db.execute('UPDATE events SET ordinal=7')
            receiptpath=directory/'rank-0/0000/receipt.json';receipt=json.loads(receiptpath.read_bytes())
            receipt['databases']['0000']['sha256']=baseline.sha(dbpath);receiptpath.write_bytes(baseline.canonical(receipt))
            results=[];observations=[]
            for verifier,hook in ((baseline,None),(candidate,None),(candidate,observations.append)):
                if verifier is candidate:verifier.PROGRESS=hook
                try:result=verifier.verify_rank(directory,**inputs)
                except AssertionError:results.append(('rejected',None))
                else:results.append(('accepted',result))
            assert results[0]==results[1]==results[2]
            assert results[0][0]==('accepted' if case in ('valid','integrity-progress') else 'rejected')
            stages={}
            for row in observations:
                stage=row['stage']
                if stage not in stages:assert row['completed']==0 and row['outcome'] is None
                else:assert row['completed']>=stages[stage]['completed'] and row['unit']==stages[stage]['unit']
                stages[stage]=row
            if case in ('valid','integrity-progress'):
                assert all(r['outcome']=='completed' for r in stages.values())
                assert stages['events:0000']['completed']==1
                assert stages['factors:0000']['completed']==1
            if case=='integrity-progress':
                assert stages['sqlite_integrity:0000']['completed']>=100000
            controls.append({'case':case,'same_result_with_and_without_observer':True,'observer_records':len(observations)})
        candidate.PROGRESS=None
    print(json.dumps({'controls':controls,'scientific_acceptance':False,'real_archive_processed':False,'sqlite_VM_instructions_are_not_rows_or_disk_bytes':True}))
if __name__=='__main__':main()
