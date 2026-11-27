"""Independently inspect an immutable unit 14 single-event archive extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

SOURCE_HISTORY='2be940ee8f6e96e7d9f5147527f52edcaab836ea8eaf7f6d8713744140951f9c'
CHECKPOINT='41c11d7f1760e5b34fc5b90aef56e3c5c2517b072c69ab644d1018064dc50915'
EVENT='nominal-10hz:testoutput_CAV_data_2022-03-17-11-02-23_1:000273'
LINE='a9e903e958758354b06fd513c5002d57da2869cdbefdacb7e6e8d0ab42d390f3'
BUDGET=dict(prefix=1000000,frontier=65536,replay_operations=65536)


def read(path):
    return json.loads(path.read_bytes())


def size_rows(db):
    rows=db.execute('SELECT component,live FROM component_catalog').fetchall()
    ranges=dict(db.execute('SELECT component,SUM(last_id-first_id+1) FROM retired_prefix_ranges GROUP BY component'))
    assert ranges and ranges.keys() <= {component for component,live in rows if not live}
    shared=db.execute('SELECT count(*) FROM retired_prefix_payload').fetchone()[0]
    separate=sum(db.execute(f'SELECT count(*) FROM pc{int(i)}_prefixes').fetchone()[0] for i,_ in rows if i not in ranges)
    return dict(physical_prefix_records=shared+separate,logical_prefix_records=sum(ranges.values())+separate,
                shared_retired_physical_records=shared,shared_retired_prefix_references=sum(ranges.values()),
                range_descriptors=db.execute('SELECT count(*) FROM retired_prefix_ranges').fetchone()[0])


def check(directory,registered_sql_sha):
    root=directory.resolve()
    path=root/'diagnostic-copy.sqlite'
    assert len(registered_sql_sha)==64 and not any(Path(str(path)+suffix).exists() for suffix in ('-journal','-wal','-shm'))
    with path.open('rb') as raw:
        assert hashlib.file_digest(raw,'sha256').hexdigest()==registered_sql_sha
    with sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        assert db.execute('PRAGMA quick_check').fetchall()==[('ok',)]
        if db.execute('SELECT count(*) FROM events').fetchone()!=(274,):
            raise ValueError('expected 274 committed events after event 273')
        history=hashlib.sha256()
        seen=0
        for ordinal,*fields in db.execute('SELECT ordinal,event_id,request,prediction,audit FROM events WHERE ordinal<273 ORDER BY ordinal'):
            assert ordinal==seen
            seen+=1
            for field in fields:
                data=field.encode() if isinstance(field,str) else field
                history.update(len(data).to_bytes(8,'big'))
                history.update(data)
        assert seen==273 and history.hexdigest()==SOURCE_HISTORY
        event,prediction,raw_audit=db.execute('SELECT event_id,prediction,audit FROM events WHERE ordinal=273').fetchone()
        assert event==EVENT and prediction==(root/'prediction.json').read_bytes() and raw_audit==(root/'audit.json').read_bytes()
        ledger=size_rows(db)
        audit=json.loads(raw_audit)
        assert audit['prefix_storage_accounting']==ledger
        assert 0<ledger['physical_prefix_records']==audit['total_prefix_nodes']<=BUDGET['prefix']
        assert 0<=audit['total_frontier']<=BUDGET['frontier'] and 0<=audit['state_updates']<=BUDGET['replay_operations']
        config=json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        assert (config['max_total_prefix_nodes'],config['max_total_frontier'],config['state']['max_replay_operations'])==(1000000,65536,65536)
    start=read(root/'transaction-start.json')
    result=read(root/'terminal.json')
    assert start['ordinal']==result['ordinal']==273 and start['event_id']==result['event_id']==EVENT
    assert start['permitted_event_calls']==1 and start['event_line_sha256']==LINE
    assert start['budget']==result['budget']==BUDGET and start['cards']==result['card_names'] and len(start['cards'])==4
    assert result['checkpoint_before']['sha256']==CHECKPOINT and result['post_event_sqlite_sha256']==registered_sql_sha
    assert result['committed_events']==274 and result['historical_events_verified']==273 and result['historical_sha256']==SOURCE_HISTORY
    assert result['ledger']==ledger and result['frontier']==audit['total_frontier'] and result['state_updates']==audit['state_updates']
    return dict(unit=14,ordinal=273,event_id=EVENT,historical_events_verified=273,history_sha256=SOURCE_HISTORY,
                committed_events=274,diagnostic_sqlite_sha256=registered_sql_sha,diagnostic_sqlite_bytes=path.stat().st_size,
                ledger=ledger,budget=BUDGET,single_event_readback_passed=True,complete_unit_accepted=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--registered-sqlite-sha256',required=True)
    args=parser.parse_args()
    print(json.dumps(check(args.directory,args.registered_sqlite_sha256),indent=2))
