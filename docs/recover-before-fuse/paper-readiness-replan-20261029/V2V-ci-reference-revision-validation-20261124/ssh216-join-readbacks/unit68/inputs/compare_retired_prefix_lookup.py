"""Measure an auxiliary in-memory index against the exact frozen prefix lookup."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import zip_longest
import sqlite3
import sys
import time

COLUMNS = 'h,parent,depth,choice,root,previous_root'


def benchmark(db, samples):
    start = time.perf_counter()
    # Only the logical handle and physical row identity are copied. Component
    # membership and the six returned fields always come from the source DB.
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TEMP TABLE lookup(h INTEGER,id INTEGER,PRIMARY KEY(h,id)) WITHOUT ROWID')
    db.execute('INSERT INTO temp.lookup SELECT h,id FROM main.retired_prefix_payload')
    setup = time.perf_counter()-start
    size = db.execute('PRAGMA temp.page_count').fetchone()[0]*db.execute('PRAGMA temp.page_size').fetchone()[0]
    fields = ','.join('p.'+name for name in COLUMNS.split(','))
    query = f'''SELECT {fields} FROM temp.lookup l
                CROSS JOIN main.retired_prefix_ranges r
                CROSS JOIN main.retired_prefix_payload p
                WHERE l.h=? AND r.component=? AND l.id BETWEEN r.first_id AND r.last_id AND p.id=l.id'''
    timings = [0.,0.]
    cases = 0
    verified_rows = 0
    components = 0
    for c, in db.execute('SELECT DISTINCT component FROM main.retired_prefix_ranges ORDER BY component'):
        assert type(c) is int and c > 0
        view = f'pc{c}_prefixes'
        components += 1
        # Walk both relations to prove equivalence even for handles omitted by
        # the timed sample. A unique component-local h makes each point lookup
        # a restriction of this same relation.
        original_rows = db.execute(f'SELECT {COLUMNS} FROM main.{view} ORDER BY h')
        indexed_rows = db.execute(f'''SELECT {fields} FROM main.retired_prefix_ranges r
                                   JOIN main.retired_prefix_payload p ON p.id BETWEEN r.first_id AND r.last_id
                                   JOIN temp.lookup l ON l.h=p.h AND l.id=p.id
                                   WHERE r.component=? ORDER BY l.h''',(c,))
        previous = None
        for original_row,indexed_row in zip_longest(original_rows,indexed_rows):
            if (original_row is None or original_row != indexed_row or type(original_row[0]) is not int
                    or original_row[0] == previous):
                raise ValueError(f'Complete retired-prefix relation differs in component {c}')
            previous = original_row[0]
            verified_rows += 1
        original = f'SELECT {COLUMNS} FROM main.{view} WHERE h=?'
        # Deterministic and spread across the handle domain, including gaps.
        lo,hi = db.execute(f'SELECT min(h),max(h) FROM main.{view}').fetchone()
        if lo is None:
            handles = [0]
        else:
            handles = sorted({lo-1,hi+1,*(lo + i*(hi-lo)//(samples-1) for i in range(samples))})
        for h in handles:
            results = []
            for idx,(sql,args) in enumerate(((original,(h,)),(query,(h,c)))):
                start = time.perf_counter()
                results.append(db.execute(sql,args).fetchall())
                timings[idx] += time.perf_counter()-start
            if results[0] != results[1] or len(results[0]) > 1:
                raise ValueError(f'Lookup mismatch or duplicate handle {h} in component {c}')
            cases += 1
    if not verified_rows:
        raise ValueError('No retired prefix records for comparison')
    return dict(verified_rows=verified_rows,components=components,lookups=cases,temp_index_bytes=size,setup_seconds=setup,
                original_lookup_seconds=timings[0],indexed_lookup_seconds=timings[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('database',type=Path)
    ap.add_argument('--database-sha256',required=True)
    ap.add_argument('--samples',type=int,default=16)
    args=ap.parse_args()
    if sys.platform!='linux' or args.samples < 2:
        raise ValueError('Use a Linux worker and at least two sample points')
    path=args.database.resolve(strict=True)
    def verify():
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=args.database_sha256:
                raise ValueError('Database digest differs')
    verify()
    db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        result=benchmark(db,args.samples)
    finally:
        db.close()
    verify()
    print(json.dumps(dict(result,database_sha256=args.database_sha256,sqlite=sqlite3.sqlite_version)))


if __name__=='__main__':
    main()
