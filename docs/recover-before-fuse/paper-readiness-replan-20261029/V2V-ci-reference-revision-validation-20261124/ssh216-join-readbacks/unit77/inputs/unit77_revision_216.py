"""Check resumed activation charges and revised CI applicability on unit 77's immutable DB."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import zipfile

INPUT = Path('/inputs')
WORK = Path('/clearml_agent_cache')
OUT = Path('/result')
DB = Path('/production-db.sqlite')
INDEX = WORK/'component-relations.sqlite'
PIN = '46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d'
RUNTIME = WORK/'ci-runtime'
WIDTH = 8


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(name, value):
    tmp = OUT/(name+'.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False)+'\n')
    os.replace(tmp,OUT/name)


def uri(p):
    return p.as_uri()+'?mode=ro&immutable=1'


def prepare():
    assert sha(DB) == PIN
    spec = json.loads((INPUT/'unit77.json').read_bytes())
    assert spec['database']['sha256'] == PIN and DB.stat().st_size == spec['database']['bytes']
    temp = INDEX.with_suffix('.partial')
    if not INDEX.exists():
        if temp.exists():temp.unlink()
        with closing(sqlite3.connect(temp)) as db:
            db.execute('ATTACH DATABASE ? AS orig',(uri(DB),))
            catalog = list(db.execute('SELECT component FROM orig.component_catalog ORDER BY component'))
            for c, in catalog:
                assert type(c) is int and c>0
                for suffix, key in [('prefixes','h'),('observations','i')]:
                    name = f'pc{c}_{suffix}'
                    if db.execute('SELECT type FROM orig.sqlite_schema WHERE name=?',(name,)).fetchone()!=('view',):
                        continue
                    db.execute(f'CREATE TABLE main.{name} AS SELECT * FROM orig.{name}')
                    db.execute(f'CREATE UNIQUE INDEX ix_{name} ON {name}({key})')
                    # Exact full-row equality, including bytes and SQLite scalar values.
                    first = db.execute(f'SELECT * FROM orig.{name} ORDER BY {key}')
                    second = db.execute(f'SELECT * FROM main.{name} ORDER BY {key}')
                    assert all(a==b for a,b in zip(first,second,strict=True))
                if c%50==0:print('indexed original component relations',c,flush=True)
            db.execute('CREATE TABLE db_identity(sha TEXT)')
            db.execute('INSERT INTO db_identity VALUES(?)',(PIN,))
            db.commit()
        os.rename(temp,INDEX)
    assert sha(DB)==PIN
    package=Path('/prior-roundoff/runtime.zip')
    assert sha(package)=='8abf20e0d3d7e0edd48b76c6a71036cd25b3fc3230fce617f10a905449e1a1c9'
    RUNTIME.mkdir(exist_ok=True)
    with zipfile.ZipFile(package) as z:
        for name in z.namelist():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            p=RUNTIME/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(name))
    write('index-readback.json',dict(database_sha256=PIN,auxiliary_sha256=sha(INDEX),runtime_sha256=sha(package)))


def indexed(path):
    assert path==DB
    db=sqlite3.connect(uri(DB),uri=True)
    db.execute('ATTACH DATABASE ? AS aux',(uri(INDEX),))
    assert db.execute('SELECT sha FROM aux.db_identity').fetchone()==(PIN,)
    for name, in db.execute("SELECT name FROM aux.sqlite_schema WHERE type='table' AND name GLOB 'pc[0-9]*'").fetchall():
        db.execute(f'CREATE TEMP VIEW {name} AS SELECT * FROM aux.{name}')
    return db


def charge_init(barrier):
    import parallel_activation_charges as charges
    charges.init_rank(barrier)
    charges.readonly=indexed


def charges():
    import parallel_activation_charges as engine
    # The registered driver chooses a spawn pool. Install the read-only auxiliary
    # relation mapping separately on every child's connection.
    engine.init_rank=charge_init
    engine.readonly=indexed
    manifest=INPUT/'unit77.json'
    out=engine.check(DB,manifest,sha(manifest),workers=WIDTH)
    spec=json.loads(manifest.read_bytes())
    out.update(unit=77,archive=spec['archive'],task='ssh216-unit77-charges',index_readback_sha256=sha(OUT/'index-readback.json'))
    write('charges.json',out)


def ci_rank(rank, group, manifest, tolerance):
    import roundoff_216 as engine
    engine.database=indexed
    return engine.rank_run(77,rank,RUNTIME,DB,manifest,group,tolerance)


def ci():
    from scan_ci_state_charges import inspect
    sys.path.insert(0,str(RUNTIME))
    import direct_ci_case as direct
    import verify_late_ci_histories as late
    cfg=json.loads((INPUT/'unit77.json').read_bytes())
    dec=json.loads((INPUT/'decision.json').read_bytes())
    env,blas,witnesses,physical=direct.environment(RUNTIME,direct.PREFILTER)
    (OUT/'unit77').mkdir(exist_ok=True)
    with closing(indexed(DB)) as db:
        inputs=direct.input_and_factor_history(db,cfg['case'],physical,env['np'])
        census=inspect(db,cfg['case'])
        assert census['top_level_unmapped_states']==0
        groups=[[] for _ in range(WIDTH)]
        for row in census['by_component']:
            c=row['component']
            assert db.execute(f'SELECT c.i FROM pc{c}_observations c LEFT JOIN main.observations o ON o.node_id=c.node_id WHERE o.i IS NULL OR o.raw IS NOT c.raw LIMIT 1').fetchone() is None
            handles=[h for h,_ in late.late_handles(db,c)]
            assert len(set(handles))==len(handles)==row['late_histories']
            for i in range(WIDTH):
                if handles[i::WIDTH]:groups[i].append((c,handles[i::WIDTH]))
    totals=census['totals']
    print('CI histories and steps',totals['late_histories'],totals['late_history_steps']-totals['late_histories'],flush=True)
    with ProcessPoolExecutor(WIDTH,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(ci_rank,i,g,direct.PREFILTER,dec['trace_tolerance']) for i,g in enumerate(groups)]
        reports=[f.result() for f in futures]
    assert len({r['pid'] for r in reports})==WIDTH
    counts={k:sum(r['counts'][k] for r in reports) for k in reports[0]['counts']}
    for row in census['by_component']:
        k=row['component']; hh,ss=map(sum,zip(*(r['by_component'].get(k,[0,0]) for r in reports)))
        assert hh==row['late_histories'] and ss==row['late_history_steps']-hh
    assert counts['histories']==totals['late_histories'] and counts['ci_steps']==totals['late_history_steps']-counts['histories']
    assert sha(DB)==PIN
    write('ci-review.json',dict(unit=77,database_sha256=PIN,archive=cfg['archive'],reference_sha256=sha(INPUT/'decision.json'),
        inputs=inputs,totals=totals,counts=counts,blas=blas,witnesses=witnesses,
        ranks=[sha(OUT/'unit77'/f'rank-{i}-result.json') for i in range(WIDTH)],
        index_readback_sha256=sha(OUT/'index-readback.json'),
        requires_recursive_replay=counts['nonpositive_or_branch_disagreement']>0,
        within_registered_tolerance=all(counts[k]==0 for k in ('nonpositive_or_branch_disagreement','intermediate_outside_tolerance','archive_outside_tolerance'))))


if __name__=='__main__':
    assert __debug__ and sys.version_info[:2]==(3,12)
    {'index':prepare,'charges':charges,'ci':ci}[sys.argv[1]]()
