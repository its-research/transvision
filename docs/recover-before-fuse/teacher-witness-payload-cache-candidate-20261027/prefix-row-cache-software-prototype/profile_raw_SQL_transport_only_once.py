"""One exploratory raw SQL transport diagnostic on an already accepted input.

Not a teacher run, target/state verification, end-to-end comparison or formal
same-resource benchmark. Existing Mac workload is not isolated. All failed
inputs/outputs survive; no automatic retry.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import sqlite3
import time

P = Path(__file__).resolve().parent
B = Path('/Volumes/Data/test/recover-before-fuse')
DB = B / 'teacher-hotpath-candidate-v2-20261022/readback/results/candidate/sequence-0.sqlite'
SHA = '673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'
OUT = P / 'raw-SQL-transport-profile-once'
OUT.mkdir(exist_ok=False)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):
            h.update(b)
    return h.hexdigest()

assert digest(DB)==SHA
assert not any(Path(str(DB)+s).exists() for s in ('-wal','-shm','-journal'))
assert not any(p.is_symlink() for p in (DB,*DB.parents))
history=[]
with sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
    for ordinal,payload in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
        for selection in json.loads(payload)['allocation_trace']:
            tr=selection['allocation_training'];ctx=tr['causal_search_context']
            for c in ctx['components']:
                history.append(('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i',(int(c),)))
            for r in tr['candidates']:
                c=r['component'];n=ctx['components'][str(c)]['nodes']
                history.append((f'SELECT source,frame FROM pc{c}_observations WHERE i<? ORDER BY i',(n,)))
                history.append((f'SELECT i,p,w FROM pc{c}_potentials WHERE i<? ORDER BY i,p',(n,)))
assert len(history)==80166 and len(set(history))==269

def module(name,filename):
    spec=importlib.util.spec_from_file_location(name,P/filename)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

base=module('base_payload_transport_only','frozen_payload_cache_reader.py')
c64=module('rows64_transport_only','compact_teacher_prefix_rows_candidate.py')
c128=module('rows128_transport_only','compact_teacher_prefix_rows_128_candidate.py')
assert digest(P/'frozen_payload_cache_reader.py')=='42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'
assert digest(P/'raw_prefix_rows.py')=='c36cd1d8b8224beff88d03dd93b106b865e803aea1b49164c7170ac76fc43def'
connections=[]
try:
    for name,m in [('payload_only_baseline',base),('raw_rows_64',c64),('raw_rows_128',c128)]:
        c=m.connect(DB,SHA);connections.append((name,c))
    # Check complete raw primitive tuples for every distinct query, outside the
    # timed passes. This checks transport only, not any oracle computation.
    expected={q:connections[0][1].execute(*q).fetchall() for q in dict.fromkeys(history)}
    for name,c in connections[1:]:
        for q,rows in expected.items():
            assert c.execute(*q).fetchall()==rows,(name,q)
        c._prefix_rows._cache.clear();c._prefix_rows._bytes=0
        c._prefix_rows.metrics=dict(hits=0,misses=0,evictions=0,bypasses=0)
    result=[]
    expected_total_rows=sum(len(expected[q]) for q in history)
    for name,c in connections:
        wall=time.monotonic();cpu=time.process_time();rows=0
        for sql,params in history:
            # Match SQL result materialization, not frozen oracle arithmetic or
            # its per-factor list construction, JSON decoding or math.
            rows+=len(list(c.execute(sql,params)))
        cpu=time.process_time()-cpu;wall=time.monotonic()-wall
        assert rows==expected_total_rows
        row={'variant':name,'logical_requests':len(history),'returned_primitive_rows':rows,
             'wall_seconds':wall,'CPU_seconds':cpu}
        if name!='payload_only_baseline':
            row['actual_transport_cache_metrics']=c.raw_query_metrics()
        result.append(row)
        print(json.dumps(row),flush=True)
    assert digest(DB)==SHA
    proof={'at':datetime.datetime.now().astimezone().isoformat(),'database':str(DB),
           'database_SHA_before_and_after':SHA,'unique_query_complete_raw_row_equality_checked':269,
           'sequence_of_logical_requests':len(history),'passes':result,
           'scope':'One pass per variant, raw SQLite result materialization only, Mac not isolated; baseline then64 then128. Not formal cost data or end-to-end oracle timing.',
           'oracle_source_imported_or_executed':False,'teacher_targets_or_states_recomputed':False,
           'numeric_tolerance_or_model_changed':False,'full46_accepted':False,
           'production_entry_changed':False,'Linux_gate_bypassed':False,
           'remaining':['Real complete frozen-oracle result equality and end-to-end costs in a separately admitted Linux execution.',
                        'Formal isolated repetitions and full-cohort resource curves remain separate.']}
    with (OUT/'result.json').open('x') as f:
        json.dump(proof,f,indent=2,allow_nan=False);f.write('\n')
finally:
    for _,c in connections:c.close()
