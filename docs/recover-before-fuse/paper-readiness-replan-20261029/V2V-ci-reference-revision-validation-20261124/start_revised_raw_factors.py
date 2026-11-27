"""Bind the accepted CI revision's candidate archives to the original raw/factor checkers."""
import ast
import json
from pathlib import Path
from prepare_control_census import ClearML, ROOT, digest, encoded, metadata_for, register_derived_task, enqueue_on_idle_four, save_once

PARENT = '9d81e342b7dd45d29e0e75f184163db3'
REPLAY = '7edb56d6827e4bf2af34e7e8db2c9e1d'
POOLS = {'GPU4-A100': '10.100.34.18-A100', 'GPU4-2080ti': 'ubuntu26-2'}

READBACK = """                reg=slot/'candidate.tar.gz'
                download_registered(pin['archive_ref'],reg)
                member='replay/sequence-0.sqlite'
                dbfile=slot/'sequence.sqlite'
                trace=slot/'counts.jsonl'
                with tarfile.open(reg) as ar:
                    names=ar.getnames()
                    for name,dest in [(member,dbfile),('ci-event-counts.jsonl',trace)]:
                        assert names.count(name)==1
                        m=ar.getmember(name)
                        assert m.isfile()
                        with ar.extractfile(m) as inp,dest.open('xb') as out: shutil.copyfileobj(inp,out,2**20)
                    assert all(member+s not in names for s in ('-journal','-wal','-shm'))
                assert sha(trace)==pin['event_counts_sha256']
                db_sha=sha(dbfile)
                with sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as conn,trace.open() as records:
                    assert conn.execute('PRAGMA quick_check').fetchall()==[('ok',)]
                    rows=conn.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal')
                    count=0
                    for (ordinal,event,prediction,audit),line in zip(rows,records,strict=True):
                        record=json.loads(line)
                        assert record['committed'] is True and ordinal==record['ordinal']==count
                        assert event==record['event_id']==f"nominal-10hz:{unit['sequence_id']}:{ordinal:06d}"
                        assert hashlib.sha256(prediction).hexdigest()==record['prediction_sha256']
                        assert hashlib.sha256(audit).hexdigest()==record['audit_sha256']
                        count+=1
                    assert count==unit['events']
                    factor_rows=conn.execute('SELECT COUNT(*) FROM observations').fetchone()[0]
                    assert factor_rows==unit['expected_original_factor_rows']
                evidence=dict(unit=num,producer=pin['producer'],archive=pin['archive'],database=dict(member=member,bytes=dbfile.stat().st_size,sha256=db_sha),events=count,factor_rows=factor_rows,all_event_ids_and_serialized_outputs_verified=True,reference_sha256=REFERENCE_DECISION,pair_sha256=pin['pair_sha256'])
                assert task.upload_artifact('unit%d-independent-archive-readback'%num,evidence,wait_on_upload=True)
"""

def main():
    assert __debug__
    c=ClearML()
    parent=c.get_task(PARENT)
    replay=c.get_task(REPLAY)
    assert replay['status']=='completed'
    decision=(ROOT/'project-acceptance-reference.json').read_bytes()
    plan=json.loads((ROOT/'validation-plan.json').read_bytes())
    def proof(key):
        art=metadata_for(replay,key)
        body=c.read_artifact(art)
        assert len(body)==art['content_size'] and digest(body)==art['hash']
        return json.loads(body),art['hash']
    outcome,_=proof('ci-revision-four-lane-outcome')
    assert outcome['errors']==[]
    specs=[]
    for n in (34,43):
        pair,pin=proof(outcome['pairs'][str(n)]['key'])
        assert pin==outcome['pairs'][str(n)]['sha256']
        assert pair['source_binding']['sha256']==json.loads(decision)['source_binding_sha256']
        lane=pair['lanes'][f'{n}-candidate']
        arc=lane['archive']
        trace,trace_pin=proof(lane['trace']['key'])
        assert trace_pin==lane['trace']['sha256'] and trace['unit']==n and trace['mode']=='candidate'
        assert trace['full_replay_finished'] and trace['committed_events']==221 and lane['exit_code']==0
        a=metadata_for(replay,arc['key'])
        assert arc['task']==REPLAY and (a['hash'],a['content_size'])==(arc['sha256'],arc['bytes'])
        spec={k:v for k,v in plan['units'][n].items() if k!='unit'}
        specs.append(dict(unit=n,producer=REPLAY,spec=spec,archive_ref=arc,archive={k:arc[k] for k in ('bytes','sha256')},event_counts_sha256=trace['event_counts_sha256'],pair_sha256=pin))
    src=parent['script']['diff']
    s=src.index('                previous=Task.get_task')
    e=src.index('                ckdir,scorer,binding=',s)
    src=src[:s]+READBACK+src[e:]
    tree=ast.parse(src)
    assignment,=[x for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='SPECS']
    lines=src.splitlines(True)
    lines[assignment.lineno-1:assignment.end_lineno]=['SPECS='+repr(specs)+'\n','REFERENCE_DECISION='+repr(digest(decision))+'\n']
    src=''.join(lines).replace("'seed1337','seed2027','seed3407'","'seed2027'").replace("('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7')",repr(tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7'))))
    compile(src,'revised_raw_factors.py','exec')
    task=register_derived_task(c,parent,'V2V revised CI 34 43 archive raw factors '+digest(src.encode())[:14],'revised_raw_factors.py',src)
    save_once(ROOT/'revised-raw-factors-task.json',encoded(dict(task=task['id'],source_sha256=digest(src.encode()),parent=PARENT,reference_sha256=digest(decision),specs=specs)))
    print(task['id'],task['status'],enqueue_on_idle_four(c,task['id'],pool_hosts=POOLS) if task['status']=='created' else '')
if __name__=='__main__':main()
