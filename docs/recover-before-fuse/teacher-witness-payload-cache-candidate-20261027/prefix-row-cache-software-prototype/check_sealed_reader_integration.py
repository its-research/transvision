"""Physical synthetic SQLite integration; does not open experimental inputs."""
from pathlib import Path
import hashlib
import json
import sqlite3
import zlib
import compact_teacher_prefix_rows_candidate as candidate

P = Path(__file__).resolve().parent
F = P / 'sealed-synthetic-fixtures'
F.mkdir(exist_ok=False)
path = F / 'synthetic.sqlite'
raw = b'{"k":1}'
raw_sha = hashlib.sha256(raw).hexdigest()
db = sqlite3.connect(path)
db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB);'
                 'CREATE TABLE component_members(component,local_i,global_i);'
                 'CREATE TABLE pc60_observations(i,source,frame);'
                 'CREATE TABLE pc60_potentials(i,p,w);')
db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)', (raw_sha, len(raw), zlib.compress(raw)))
db.executemany('INSERT INTO component_members VALUES(?,?,?)', [(60,i,20+i) for i in range(6)])
db.executemany('INSERT INTO pc60_observations VALUES(?,?,?)', [(i,'source',str(i)) for i in range(6)])
db.executemany('INSERT INTO pc60_potentials VALUES(?,?,?)', [(i,-1,float(i)/3) for i in range(6)])
db.commit(); db.close()
digest = hashlib.sha256(path.read_bytes()).hexdigest()
checks = []
assert candidate.connect.__code__ is candidate.base.connect.__code__
assert candidate.open_compressed.__wrapped__.__code__ is candidate.base.open_compressed.__wrapped__.__code__
assert candidate.base.connect.__globals__['_ReadOnly'] is candidate.base._ReadOnly
assert candidate.base.open_compressed.__wrapped__.__globals__['connect'] is candidate.base.connect
checks.append('original connection and compressed-input guard code retained; base globals untouched')
original = candidate.base.connect(path,digest)
got = candidate.connect(path,digest)
assert isinstance(got, sqlite3.Connection)
checks.append('real SQLite Connection and context-manager protocol retained')
qs = [('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i',(60,)),
      ('SELECT source,frame FROM pc60_observations WHERE i<? ORDER BY i',(6,)),
      ('SELECT i,p,w FROM pc60_potentials WHERE i<? ORDER BY i,p',(6,))]
for sql,args in qs:
    expected = original.execute(sql,args).fetchall()
    assert got.execute(sql,args).fetchall() == expected
    assert got.execute(sql,args).fetchall() == expected
    checks.append('full raw-row/order parity on first query and cached repeat: '+sql)
metrics = got.raw_query_metrics()
assert metrics['hits'] == metrics['misses'] == 3 and metrics['cache_entries'] == 3
checks.append('actual SQL connection exposes 3 misses and 3 cache hits')
payload_query = 'SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?'
for _ in range(2):
    a=original.execute(payload_query,(raw_sha,)).fetchone()
    b=got.execute(payload_query,(raw_sha,)).fetchone()
    assert a == b and zlib.decompress(b[1]) == raw
checks.append('original compact witness reconstruction/payload cache preserved byte for byte')
try:
    got.execute('INSERT INTO component_members VALUES(60,9,9)')
    raise AssertionError('source write accepted')
except sqlite3.OperationalError:
    checks.append('sealed source SQLite rejects writes')
with got:
    assert got.execute(*qs[0]).fetchall() == original.execute(*qs[0]).fetchall()
checks.append('Connection context manager preserved')
got.close(); original.close()
assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
checks.append('full physical source SHA unchanged after reader closes')
try:
    candidate.connect(path,'0'*64)
    raise AssertionError('wrong database SHA accepted')
except ValueError:
    checks.append('incorrect physical database SHA rejected')
marked = F / 'unsealed.sqlite'; marked.write_bytes(path.read_bytes())
Path(str(marked)+'-wal').write_bytes(b'preserved synthetic unsealed marker')
try:
    candidate.connect(marked,digest)
    raise AssertionError('unsealed database accepted')
except ValueError:
    checks.append('WAL-marked source rejected without attempting recovery')
linked = F / 'linked.sqlite'; linked.symlink_to(path)
try:
    candidate.connect(linked,digest)
    raise AssertionError('symlink accepted')
except ValueError:
    checks.append('symlink source rejected')
try:
    candidate.pinned_module('frozen_payload_cache_reader.py','0'*64,'bad_pin')
    raise AssertionError('wrong dependency SHA accepted')
except ValueError:
    checks.append('incorrect reader dependency SHA rejected before import')
proof={'integration_software_checks_passed':len(checks),'checks':checks,
       'synthetic_input_path':str(path),'synthetic_input_SHA_before_and_after':digest,
       'candidate_reader_sha256':hashlib.sha256((P/'compact_teacher_prefix_rows_candidate.py').read_bytes()).hexdigest(),
       'raw_rows_sha256':candidate.ROWS_SHA,'base_reader_sha256':candidate.BASE_SHA,
       'frozen_guard_code_objects_retained':True,'new_candidate_factory_bound_explicitly':True,
       'numeric_functions_changed_or_executed':False,'real_teacher_input_opened':False,
       'real_end_to_end_comparison_complete':False,'production_entry_replaced':False,
       'published_or_dispatched':False,'scientific_qualification':False,
       'limits':['Synthetic integration is not full real-input equivalence or a performance result.',
                 'New reader has distinct source/dependency identities and requires a separately bound verification entry.',
                 'Existing 1687784-byte overlay and its approved Linux load remain separate.']}
with (P/'sealed-reader-integration-software-checks.json').open('x') as f:
    json.dump(proof,f,indent=2);f.write('\n')
print(json.dumps({'integration_software_checks_passed':len(checks),'real_numeric_execution':False}))
