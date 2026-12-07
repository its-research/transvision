"""Synthetic transport checks only: no teacher DB, model, oracle or benchmark."""
from pathlib import Path
import hashlib
import json
import sqlite3
from raw_prefix_rows import RawPrefixRows

P = Path(__file__).resolve().parent
checks = []

def fixture():
    db = sqlite3.connect(':memory:')
    db.executescript('CREATE TABLE component_members(component,local_i,global_i);'
                     'CREATE TABLE pc60_observations(i,source,frame);'
                     'CREATE TABLE pc60_potentials(i,p,w);'
                     'CREATE TABLE pc61_potentials(i,p,w);')
    db.executemany('INSERT INTO component_members VALUES(?,?,?)', [(60, i, 10 + i) for i in range(12)])
    db.executemany('INSERT INTO pc60_observations VALUES(?,?,?)', [(i, 'source', str(i)) for i in range(12)])
    values = [(i, p, (i + p) / 7) for i in range(12) for p in range(-1, i)]
    db.executemany('INSERT INTO pc60_potentials VALUES(?,?,?)', values)
    db.executemany('INSERT INTO pc61_potentials VALUES(?,?,?)', values)
    return db

queries = [('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (60,)),
           ('SELECT source,frame FROM pc60_observations WHERE i<? ORDER BY i', (12,)),
           ('SELECT i,p,w FROM pc60_potentials WHERE i<? ORDER BY i,p', (12,))]
db = fixture()
wrapped = RawPrefixRows(db)
for sql, params in queries:
    expected = db.execute(sql, params).fetchall()
    assert wrapped.execute(sql, params).fetchall() == expected
    assert wrapped.execute(sql, params).fetchall() == expected
    checks.append('exact rows/order preserved on miss and hit: ' + sql)
assert wrapped.metrics['hits'] == wrapped.metrics['misses'] == 3
a = wrapped.execute(*queries[2])
b = wrapped.execute(*queries[2])
assert a.fetchone() == b.fetchone()
assert a.fetchmany(2) == b.fetchmany(2)
assert a.fetchall() == b.fetchall()
assert a.fetchone() is None
checks.append('independent cursor positions and mixed fetch protocol')
c = wrapped.execute(*queries[0]); c.close()
try:
    c.fetchone()
    raise AssertionError('closed cursor accepted')
except sqlite3.ProgrammingError:
    checks.append('closed cursor rejected')
sql, _ = queries[2]
assert wrapped.execute(sql, (5,)).fetchall() == db.execute(sql, (5,)).fetchall()
assert wrapped.execute(sql.replace('pc60_', 'pc61_'), (12,)).fetchall() == db.execute(sql.replace('pc60_', 'pc61_'), (12,)).fetchall()
checks.append('prefix length and component are distinct cache keys')
db.row_factory = sqlite3.Row
assert isinstance(wrapped.execute(*queries[0]).fetchone(), sqlite3.Row)
db.row_factory = None
db.text_factory = bytes
assert type(wrapped.execute(*queries[1]).fetchone()[0]) is bytes
db.text_factory = str
checks.append('nondefault row/text factories bypass cache')
before = wrapped.metrics['bypasses']
assert wrapped.execute(queries[0][0] + ' ', (60,)).fetchall() == db.execute(*queries[0]).fetchall()
assert wrapped.metrics['bypasses'] == before + 1
checks.append('unrecognized SQL spelling bypasses cache')
small = RawPrefixRows(fixture(), max_entries=1, max_bytes=16384)
for q in queries[:2]:
    assert small.execute(*q).fetchall() == small.connection.execute(*q).fetchall()
assert small.metrics['evictions'] == 1 and len(small._cache) == 1 and small._bytes <= 16384
checks.append('LRU entry and accounted byte bounds')
tiny = RawPrefixRows(fixture(), max_entries=1, max_bytes=1)
c = tiny.execute(*queries[2])
expected = tiny.connection.execute(*queries[2]).fetchall()
assert [c.fetchone(), *c.fetchmany(3), *c.fetchall()] == expected
assert not tiny._cache and tiny._bytes == 0
checks.append('oversize queries preserve full streamed rows and cursor protocol without caching')
disabled = RawPrefixRows(fixture(), max_entries=0)
assert list(disabled.execute(*queries[2])) == list(disabled.connection.execute(*queries[2]))
assert disabled.metrics['bypasses'] == 1 and not disabled._cache
checks.append('zero bound disables caching')
wrapped.close()
assert not wrapped._cache and wrapped._bytes == 0
try:
    wrapped.execute(*queries[0])
    raise AssertionError('closed connection accepted')
except sqlite3.ProgrammingError:
    checks.append('close clears cache and prohibits further access')
for obj in (small, tiny, disabled):
    obj.close()
proof = {'software_checks_passed': len(checks), 'checks': checks,
         'prototype_sha256': hashlib.sha256((P / 'raw_prefix_rows.py').read_bytes()).hexdigest(),
         'only_synthetic_in_memory_SQLite': True, 'teacher_oracle_invoked': False,
         'real_database_or_model_opened': False, 'numeric_result_cache': False,
         'end_to_end_speedup_measured': False, 'production_integration_or_execution_authorized': False,
         'approved_1687784_byte_overlay_changed': False, 'remaining': [
             'Frozen-query source binding and separately SHA-bound entry integration.',
             'Full real input/output equality and end-to-end timing under separate execution admission.',
             'Actual repeated-query counts and memory peak; static query repetition alone is not profiling.']}
with (P / 'synthetic-software-checks.json').open('x') as f:
    json.dump(proof, f, indent=2); f.write('\n')
print(json.dumps({'software_checks_passed': len(checks), 'scientific_acceptance': False}))
