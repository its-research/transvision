"""Bounded SQL diagnostics on private copies of verified geometry checkpoints."""
import json
import os
from pathlib import Path
import sqlite3
import tarfile
import time
from types import SimpleNamespace


def profile(root, group, archive, progress):
    from parallel_geometry_event import install_local_component_views
    from geometry_event_parallel_probe import extract_checkpoint
    folder = root / f'sql-profile-{group}'
    folder.mkdir()
    path = folder / 'checkpoint.sqlite'
    receipt = extract_checkpoint(archive, path)
    if receipt['group'] != group or receipt['committed'] != 278:
        raise ValueError('wrong checkpoint')
    db = sqlite3.connect(path, isolation_level=None)
    rows = []
    def query(label, sql, parameters=()):
        started = time.monotonic()
        operations = 0
        def budget():
            nonlocal operations
            operations += 10000
            return int(time.monotonic()-started > 30 or operations >= 10000000)
        db.set_progress_handler(budget, 10000)
        row = dict(label=label, sql=sql, parameters=parameters)
        try:
            row['plan'] = db.execute('EXPLAIN QUERY PLAN ' + sql, parameters).fetchall()
            row['result'] = db.execute(sql, parameters).fetchmany(100)
            row['status'] = 'completed'
        except sqlite3.OperationalError as error:
            if str(error) != 'interrupted':
                raise
            row['status'] = 'budget_exhausted'
        finally:
            db.set_progress_handler(None, 0)
        row.update(seconds=time.monotonic()-started, vm_operations_lower_bound=operations)
        rows.append(row)
        print('SQL_PROFILE_STEP', group, label, row['status'], round(row['seconds'],3),
              operations, os.getpid(), flush=True)
        return row
    try:
        counts = query('observations', 'SELECT count(*),min(i),max(i) FROM observations')
        query('physical_members', 'SELECT (SELECT count(*) FROM materialized_members),(SELECT count(*) FROM retired_member_spans)')
        query('logical_members', 'SELECT count(*) FROM component_members')
        query('contiguity', 'SELECT 1 FROM component_members GROUP BY component HAVING min(local_i)!=0 OR max(local_i)!=count(*)-1 LIMIT 1')
        components = db.execute('SELECT component,count(*) FROM materialized_members GROUP BY component ORDER BY count(*) DESC LIMIT 3').fetchall()
        queries = []
        for component, size in components:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (f'pc{component}_potentials',)).fetchone():
                queries.append((f'potential-{component}', f'SELECT p,w FROM pc{component}_potentials WHERE i=? ORDER BY p', (size-1,)))
        old = [query('original-'+label, sql, args) for label, sql, args in queries]
        tracker = SimpleNamespace(db=db, store=SimpleNamespace(create_kernel=lambda *a, **kw: None))
        install_local_component_views(tracker, progress)
        for previous, (label, sql, args) in zip(old, queries):
            current = query('localized-'+label, sql, args)
            if previous['status'] == current['status'] == 'completed' and previous['result'] != current['result']:
                raise ValueError('localized potential query differs')
        if counts['status'] != 'completed':
            raise ValueError('observation inventory unavailable')
        report = dict(group=group, pid=os.getpid(), source_checkpoint=receipt,
                      diagnostics=rows, scope='bounded_sql_profile')
        (folder/'profile.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:
        db.close()
    target = root/f'sql-profile-{group}.tar.gz'
    with tarfile.open(target,'w:gz') as tar:
        tar.add(folder/'profile.json',arcname='profile.json')
    return target,None
