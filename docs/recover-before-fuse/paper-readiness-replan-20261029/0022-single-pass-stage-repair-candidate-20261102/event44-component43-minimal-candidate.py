"""Prepared, not authorized: two original snapshot calls, never a cohort retry."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,sqlite3,sys,faulthandler
B=Path('/Volumes/Data/test/recover-before-fuse')
ORACLE=B/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py'
ORACLE_SHA='2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
READER=Path('/runtime/compact_teacher_reader.py')
READER_SHA='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
DB=Path('/failure-database/state.sqlite')
DB_SHA='b79bc99d6b88d64c94b00f1c0b5b8dc9f5a9dfaf2f43477784b5b188a995b4ed'
KEYS=['a5efcf149603a8269e901bf0b45acace57e233494e12b185c7348485c29832d6','a3bc4e8aefe6f8e8e4e3066068647162b7175b5c4a4a8643a34fd0fd9af904f2']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as s:
        for b in iter(lambda:s.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    with p.open('x') as s:json.dump(v,s,indent=2,allow_nan=False);s.write('\n')
def load(name,p,pin):
    assert sha(p)==pin
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-source-only',action='store_true');ap.add_argument('--execute-authorized-once',action='store_true');ap.add_argument('--authority',type=Path);ap.add_argument('--authority-sha256');ap.add_argument('--output',type=Path);a=ap.parse_args()
    assert sys.platform=='linux' and not sys.flags.optimize
    assert sha(ORACLE)==ORACLE_SHA and sha(READER)==READER_SHA
    if a.check_source_only:
        assert not a.execute_authorized_once
        print(json.dumps(dict(source_pins_passed=True,actual_snapshot_calls=0,original_database_not_read=True)));return
    assert a.execute_authorized_once and a.authority and a.authority_sha256
    assert sha(a.authority)==a.authority_sha256
    grant=json.loads(a.authority.read_bytes())
    assert grant['scope']=='teacher1337-0022-event44-component43-two-snapshots-once'
    assert grant['explicit_user_approval_reference'] and grant['attempts']==1 and grant['automatic_retry'] is False
    assert grant['entry_sha256']==sha(Path(__file__)) and grant['witness_sha256']==KEYS
    assert grant['database_sha256']==DB_SHA and grant['oracle_sha256']==ORACLE_SHA
    assert grant['semantic_ATOL_RTOL']==[1e-8,1e-8]
    assert a.output==Path(grant['attempt_output']), 'The grant binds exactly one exclusive output directory'
    assert a.output and a.output.is_absolute() and not a.output.exists()
    assert not any(p.is_symlink() for p in [a.output,*a.output.parents])
    a.output.mkdir()
    save(a.output/'once.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),authority_sha256=a.authority_sha256,automatic_retry=False))
    assert DB.stat().st_size==1042268160 and sha(DB)==DB_SHA
    reader=load('frozen_reader',READER,READER_SHA);oracle=load('frozen_oracle',ORACLE,ORACLE_SHA)
    assert oracle.ATOL==oracle.RTOL==1e-8
    faulthandler.enable(all_threads=True)
    db=sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        for index,key in enumerate(KEYS):
            raw=reader.decode(db,key);assert hashlib.sha256(raw).hexdigest()==key
            value=json.loads(raw)
            save(a.output/('snapshot-'+str(index)+'-begin.json'),dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),witness_sha256=key,ordinal=44,component=43))
            tree=oracle.snapshot(value)
            save(a.output/('snapshot-'+str(index)+'-end.json'),dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),witness_sha256=key,original_snapshot_returned=True))
            del tree,value,raw
        save(a.output/'terminal.json',dict(both_original_snapshot_calls_returned=True,whole0022_qualified=False,crash_cause_proven=False,original_input_or_tolerance_changed=False))
    finally:db.close()
if __name__=='__main__':main()
