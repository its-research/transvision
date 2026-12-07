"""Independent post-terminal byte/database audit; never run on live databases.

Caller must establish exact-container terminal identity before invoking this
read-only verifier under its admitted CPU/RAM/storage contract.
"""
import argparse,hashlib,json,pathlib,sqlite3,itertools

CLEARML_PROFILES = {
    'clearml-projection': {
        'task':'7c9beb09c18e48999fd94e0047c81b74',
        'worker':'10.100.34.18-A100:gpu0,1,2,3',
        'source':'20dbf86ff127d559f02bc1262e525f8fe9a96f722bf1e81eea4708517c765046',
        'entry_point':'projection-real-validation.py'},
    'clearml-combined': {
        'task':'4623f764376546d7a82794405321e66a',
        'worker':'10.100.34.18-A100:gpu4,5,6,7',
        'source':'f3514ee7949eda23a0934bab49d0f28cd402d50a3fbe4ac9cf2a17b6aef4b388',
        'entry_point':'combined-real-validation.py'},
}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def check_commit(prediction, audit, previous_prediction, previous_audit):
    payload=dict(prediction); recorded=payload.pop('commit_sha256')
    assert digest(payload)==recorded,'invalid prediction digest'
    assert payload['previous_commit_sha256']==previous_prediction,'broken prediction chain'
    assert audit['prediction_sha256']==recorded,'audit prediction binding differs'
    assert audit['previous_audit_sha256']==previous_audit,'broken audit chain'
    return recorded,digest(audit)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def compare_all_tables(left, right):
    """Compare complete persistent state, including dynamically named components."""
    schema_sql="SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"
    schema=left.execute(schema_sql).fetchall()
    assert schema==right.execute(schema_sql).fetchall(),'database schemas differ'
    quote=lambda value:'"'+value.replace('"','""')+'"'
    counts={};missing=object()
    for kind,name,_,_ in schema:
        if kind!='table':continue
        columns=[r[1] for r in left.execute('PRAGMA table_info('+quote(name)+')')]
        assert columns,('table has no columns',name)
        sql='SELECT * FROM '+quote(name)+' ORDER BY '+','.join(map(quote,columns))
        count=0
        for a,b in itertools.zip_longest(left.execute(sql),right.execute(sql),fillvalue=missing):
            assert a is not missing and b is not missing and a==b,(name,count,'persistent row differs')
            count+=1
        counts[name]=count
    return counts

def check_terminal(terminal, kind):
    if kind in CLEARML_PROFILES:
        profile=CLEARML_PROFILES[kind]
        task=terminal['task']  # Fresh full tasks.get_by_id response, not progress summary.
        assert task['id']==profile['task']
        assert task['status']=='completed' and task.get('completed')
        assert task['last_worker']==profile['worker']
        assert hashlib.sha256(task['script']['diff'].encode()).hexdigest()==profile['source']
        assert task['script']['entry_point']==profile['entry_point']
        required={'baseline.sqlite','threaded.sqlite','paired-events.jsonl','paired-replay-result.json','eta.jsonl','resource-usage.json'}
        if kind=='clearml-combined':
            required.update({'native.so','resource-admission.json'})
        artifacts=task['execution']['artifacts']
        assert required.issubset({a['key'] for a in artifacts if a.get('uri')})
    elif kind=='container':
        assert terminal['container_id']=='f126bb5216fff80be2c90980f6ec9bddf190493306a6fdf66789c1dfdb09a3e1'
        state=terminal['state']
        assert state['Status']=='exited' and not state['Running'] and not state['Restarting'] and state['Pid']==0 and state['ExitCode']==0
    else:
        raise ValueError('unknown terminal authority')

def verify(root, events_path, terminal_path, terminal_kind='container'):
    terminal=json.loads(terminal_path.read_text())
    check_terminal(terminal,terminal_kind)
    assert sha(events_path)=='3c2db2445be9c26c9f9c657731278e025d840937df40e86b21709ffd3f03cb13'
    events=json.loads(events_path.read_text());assert len(events)==452
    report=json.loads((root/'paired-replay-result.json').read_text())
    assert report['passed'] and report['paired_events']==452
    if terminal_kind=='clearml-combined':
        assert report['candidate']=='combined native action and history projection'
        assert report['native_threads']==4
        assert report['per_arm_native_calls']['0']==0 and report['per_arm_native_calls']['1']>0
        admission=json.loads((root/'resource-admission.json').read_text())
        assert not admission['compute_processes'].strip()
        assert set(admission['GPU_UUIDs'])=={
            'GPU-4c2f5864-985f-a768-63f4-8e018a8722fb','GPU-decfb0b5-3433-6a46-d51f-e3e295928133',
            'GPU-fb345e2e-e231-9037-fbd3-ba0218db9997','GPU-fca4bf43-c561-4454-5a83-74680cf58784'}
    paths=[root/'baseline.sqlite',root/'threaded.sqlite'];before=[sha(p) for p in paths]
    conns=[]
    try:
        for p in paths:
            assert not p.is_symlink()
            for suffix in ('-journal','-wal'):
                sidecar=pathlib.Path(str(p)+suffix)
                assert not sidecar.exists() or sidecar.stat().st_size==0,'unreconciled SQLite sidecar'
            c=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True);conns.append(c)
            c.execute('PRAGMA query_only=ON')
            assert c.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
            assert c.execute('SELECT count(*) FROM observations').fetchone()[0]==21278
            assert c.execute('SELECT count(*) FROM events').fetchone()[0]==452
        queries={
            'events':'SELECT event_id,prediction,audit,ordinal,request FROM events ORDER BY ordinal',
            'observations':'SELECT i,node_id,raw,sha,source,frame,detection_index,state_us,arrival_us,score FROM observations ORDER BY i',
            'potentials':'SELECT i,p,w FROM potentials ORDER BY i,p',
            'meta':'SELECT k,v FROM meta ORDER BY k',
        }
        counts={};streams={};missing=object()
        previous_prediction=previous_audit='0'*64
        for table,sql in queries.items():
            h=hashlib.sha256();n=0
            for a,b in itertools.zip_longest(conns[0].execute(sql),conns[1].execute(sql),fillvalue=missing):
                assert a is not missing and b is not missing and a==b,(table,n,'row differs')
                if table=='events':
                    assert a[3]==n,'noncontiguous event ordinal'
                    assert a[0]==events[n]['event_id']
                    prediction=json.loads(a[1]);audit=json.loads(a[2])
                    assert prediction['frame_id']==events[n]['frame_id'] and audit['event_id']==events[n]['event_id']
                    previous_prediction,previous_audit=check_commit(prediction,audit,previous_prediction,previous_audit)
                elif table=='observations':
                    assert a[0]==n,'noncontiguous observation index'
                    assert hashlib.sha256(a[2]).hexdigest()==a[3],'invalid observation digest'
                encoded=json.dumps([v.hex() if isinstance(v,bytes) else v for v in a],separators=(',',':'),allow_nan=False).encode()
                h.update(len(encoded).to_bytes(8,'big'));h.update(encoded);n+=1
            counts[table]=n;streams[table]=h.hexdigest()
        assert counts['events']==452 and counts['observations']==21278
        state=json.loads(conns[0].execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
        assert state['events']==452 and state['n']==21278
        assert state['prediction_sha256']==previous_prediction and state['audit_sha256']==previous_audit
        all_table_counts=compare_all_tables(*conns)
    finally:
        for c in conns:c.close()
    after=[sha(p) for p in paths];assert before==after,'database changed during independent audit'
    assert report['database_sha256']==after,'producer database hash differs'
    return {'passed':True,'rows_compared':counts,'canonical_stream_sha256':streams,'database_sha256':after,
            'all_persistent_table_rows_compared':all_table_counts,
            'scope':'all 452 paired reference-factor events, raw observations and stored factors; source/input provenance and multicore resource qualification remain separate',
            'full_46_sequence_acceptance':False,'four_GPU_admitted':False}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=pathlib.Path,required=True);ap.add_argument('--events',type=pathlib.Path,required=True);ap.add_argument('--terminal',type=pathlib.Path,required=True)
    ap.add_argument('--terminal-kind',choices=['container',*CLEARML_PROFILES],default='container')
    a=ap.parse_args();print(json.dumps(verify(a.root,a.events,a.terminal,a.terminal_kind),indent=2))
