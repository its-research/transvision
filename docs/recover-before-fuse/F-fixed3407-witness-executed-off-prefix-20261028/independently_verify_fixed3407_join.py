"""Independent direct SQL crosscheck of the fixed 3407 executed-prefix join."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import sqlite3
import struct
import tarfile

HERE=Path(__file__).resolve().parent
JOIN=HERE/'fixed3407-executed-off-prefix-source-join.json'
OUT=HERE/'independent-fixed3407-prefix-crosscheck.json'
BASE=Path('/Volumes/Data/test/recover-before-fuse')
MAIN=BASE/'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank1-unpack/rank-1/0001/sequence-0.sqlite'
ARCHIVE=BASE/'local-workspace/transvision/docs/recover-before-fuse/recovery-off-3407-failed-output-readback-20261011/replay-rank1.tar.gz'
PINS={JOIN:'dfa60c6b41f27809a37f51be91dc7b94abf7273f2c44323241be36e8db01ae3a',
      MAIN:'90e1a0f12a527d4e154e7510fbd3eb9f1e4074e61ed760f066cf065786b16e16',
      ARCHIVE:'e680b5b1517d28a3adb77614dfd86918011fdad51e7f7ea81e41748747b37a56'}
OFF_SHA='7dd42a21607def3753f2d39df3de7a14e7fdf0062f48c86f0b24307858f335e7'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def same_value(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,float):return math.isfinite(a) and math.isfinite(b) and struct.pack('>d',a)==struct.pack('>d',b)
    return a==b


def main():
    assert not OUT.exists()
    for p,d in PINS.items():assert sha(p)==d
    record=json.loads(JOIN.read_bytes())
    assert (record['seed'],record['sequence'],record['event'],record['frame'],record['component'])==(3407,'0001',16,'000227',60)
    m=sqlite3.connect(MAIN.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        with tarfile.open(ARCHIVE,'r:gz') as tar:
            raw=tar.extractfile('rank-1/0001/sequence-0.sqlite').read()
            assert hashlib.sha256(raw).hexdigest()==OFF_SHA
            d=sqlite3.connect(':memory:');d.deserialize(raw);d.execute('PRAGMA query_only=ON');del raw
            try:
                assert d.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                checked={}
                for table,orderby,expected in [('observations','i',607),('potentials','i,p',4640)]:
                    left=list(m.execute('SELECT * FROM '+table+' WHERE i<607 ORDER BY '+orderby))
                    right=list(d.execute('SELECT * FROM '+table+' WHERE i<607 ORDER BY '+orderby))
                    assert len(left)==len(right)==expected
                    assert all(len(a)==len(b) and all(same_value(x,y) for x,y in zip(a,b)) for a,b in zip(left,right))
                    checked[table]=len(left)
                first=None
                for n in range(17):
                    a=m.execute('SELECT event_id,prediction,audit FROM events WHERE ordinal=?',(n,)).fetchone()
                    b=d.execute('SELECT event_id,prediction,audit FROM events WHERE ordinal=?',(n,)).fetchone()
                    assert a[0]==b[0]==record['events_0_through_16_source_paired'][n]['event_id']
                    pa,pb,aa,ab=(json.loads(x) for x in (a[1],b[1],a[2],b[2]))
                    assert (pa['frame_id'],pa['decision_timestamp_us'],pa['box_reference_timestamp_us']) == (pb['frame_id'],pb['decision_timestamp_us'],pb['box_reference_timestamp_us'])
                    assert aa['observation_count']==ab['observation_count'] and aa['factor_rows_sha256']==ab['factor_rows_sha256']
                    if a[1]!=b[1] and first is None:first=n
                    assert hashlib.sha256(a[1]).hexdigest()==record['events_0_through_16_source_paired'][n]['main_prediction_sha256']
                    assert hashlib.sha256(b[1]).hexdigest()==record['events_0_through_16_source_paired'][n]['off_prediction_sha256']
                assert first==record['first_prediction_divergence_ordinal']==2
                assert d.execute('SELECT count(*) FROM events').fetchone()[0]==114
            finally:d.close()
    finally:m.close()
    assert not record['full_ablation_accepted'] and record['prediction_already_diverged_before_target']
    result={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'independent_direct_SQL_prefix_crosscheck_only',
            'source_join_sha256':sha(JOIN),'main_database_sha256':sha(MAIN),'off_archive_sha256':sha(ARCHIVE),
            'off_database_sha256':OFF_SHA,'events_0_to_16_checked':17,'exact_observation_rows':checked['observations'],
            'exact_factor_rows':checked['potentials'],'float64_compared_by_bits':True,
            'first_prediction_divergence_event':2,'matched_frame_not_same_state':True,
            'full_off_replay_or_causal_benefit_accepted':False,'new_experiment_or_model_execution':False}
    with OUT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'output':str(OUT),'sha256':sha(OUT),'rows':checked,'events':17}))


if __name__=='__main__':main()
