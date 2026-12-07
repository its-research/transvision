"""Run the registered resumed-CI checks with independent, indexed component readers."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import time

import direct_ci_case as direct
import resumed_ci_case as resumed
import scan_ci_state_charges as census
import verify_late_ci_histories as late
from pool_aggregation import combine

WIDTH=16


def opened(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True)


def step(phase,**data):
    print('QUARTET_CI_STEP '+json.dumps(dict(unit=int(os.environ['QUARTET_CI_UNIT']),phase=phase,pid=os.getpid(),**data)),flush=True)


def init_workers(barrier):
    global START
    START=barrier


def prepare_component(path,work,n,amount):
    prefix=f'pc{n}_'
    with closing(sqlite3.connect(work/f'component-{n}.sqlite',uri=True)) as db:
        db.execute('PRAGMA cache_size=-4096')
        db.execute('ATTACH DATABASE ? AS original',(path.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',))
        for table,columns in [('prefixes',('h','previous_root','depth','root')),
                              ('observations',('i','state_us','source','node_id','raw')),
                              ('states',('h','payload'))]:
            name=prefix+table
            fields=','.join(columns)
            db.execute(f'CREATE TABLE {name}({columns[0]} INTEGER PRIMARY KEY,'+','.join(columns[1:])+')')
            db.execute(f'INSERT INTO main.{name}({fields}) SELECT {fields} FROM original.{name}')
        db.commit()
        mismatch=db.execute(f'SELECT c.i FROM main.{prefix}observations c LEFT JOIN original.observations o '
                            'ON c.node_id=o.node_id WHERE o.i IS NULL OR c.raw IS NOT o.raw LIMIT 1').fetchone()
        if mismatch is not None:
            raise ValueError(f'Unbound component observation {n}/{mismatch[0]}')
        row=census.inspect_component(db,n,amount)
        handles=[h for h,_ in late.late_handles(db,n)]
        assert len(set(handles))==len(handles)==row['late_histories']
        return row,handles


def catalog_rank(rank,path,work,items):
    START.wait(timeout=300)
    step('component_start',rank=rank,total=len(items))
    rows=[]
    start=time.monotonic()
    for n,amount in items:
        rows.append(prepare_component(path,work,n,amount))
        if len(rows)==1 or time.monotonic()-start>=25:
            step('component',rank=rank,done=len(rows),total=len(items),component=n)
            start=time.monotonic()
    step('component_done',rank=rank,done=len(rows),total=len(items))
    return rank,os.getpid(),rows


def replay_component(db,n,items,cfg,env,rank,done,emit):
    links={h:(p,d,r) for h,p,d,r in db.execute(f'SELECT h,previous_root,depth,root FROM pc{n}_prefixes')}
    order={i:(t,s,node) for i,t,s,node in db.execute(f'SELECT i,state_us,source,node_id FROM pc{n}_observations')}
    @lru_cache(maxsize=1024)
    def row(i):
        raw,=db.execute(f'SELECT raw FROM pc{n}_observations WHERE i=?',(i,)).fetchone()
        v=json.loads(raw)
        assert order[i]==(v['state_us'],v['node']['source_id'],v['node']['node_id'])
        return v
    result=dict(histories=0,ci_steps=0,nonpositive=0,corrected_qr_match=0,non_bitwise_states=0,max_mean=0.,max_cov=0.)
    samples=[]
    for ordinal,h in items:
        cursor=h
        indices=[]
        while True:
            parent,depth,root=links[cursor]
            indices.append(depth-1)
            if parent is None:break
            assert links[parent][1]<depth and links[parent][2]==root
            cursor=parent
        indices.sort(key=order.__getitem__)
        assert len(indices)>1 and all(order[a]<order[b] for a,b in zip(indices,indices[1:]))
        history=[row(i) for i in indices]
        if not result['histories']:
            assert history==late.ordered_history(db,n,h)
        def observe(info):
            result['nonpositive']+=1
            result['corrected_qr_match']+=int(info.get('candidate_matches_independent_QR') is True)
            if len(samples)<12:samples.append((n,ordinal,info['step'],dict(component=n,handle=h,**info)))
        payload,=db.execute(f'SELECT payload FROM pc{n}_states WHERE h=?',(h,)).fetchone()
        m,v,exact=late.replay_one(history,json.loads(payload),cfg,env,observe)
        result['max_mean']=max(result['max_mean'],m)
        result['max_cov']=max(result['max_cov'],v)
        result['non_bitwise_states']+=int(not exact)
        result['histories']+=1
        result['ci_steps']+=len(indices)-1
        done[0]+=1
        done[1]+=len(indices)-1
        emit(n)
    row.cache_clear()
    return result,samples


def replay_rank(rank,work,groups,cfg):
    START.wait(timeout=300)
    env,blas,_,_=direct.environment(Path(direct.__file__).parent,direct.PREFILTER)
    done=[0,0]
    last=0.
    target=sum(len(items) for n,items in groups)
    def emit(component,force=False):
        nonlocal last
        if force or time.monotonic()-last>=25:
            step('replay',rank=rank,component=component,histories=done[0],total_histories=target,ci_steps=done[1])
            last=time.monotonic()
    results={}
    samples=[]
    for n,items in groups:
        with closing(opened(work/f'component-{n}.sqlite')) as db:
            results[n],seen=replay_component(db,n,items,cfg,env,rank,done,emit)
        samples.extend(seen)
    assert done[0]==target
    emit(None,True)
    return dict(rank=rank,pid=os.getpid(),blas=blas,results=results,samples=samples[:12])


def run_parallel(db,case):
    path=Path(db.execute('PRAGMA database_list').fetchone()[2])
    work=path.parent/'ci-shards'
    work.mkdir()
    charges=census.event_charges(db,case)
    catalog=sorted(n for n, in db.execute('SELECT component FROM component_catalog'))
    proof=json.loads((work.parent/'charges.json').read_bytes())
    groups=[r['components'] for r in sorted(proof['rank_processes'],key=lambda r:r['rank'])]
    assert len(groups)==WIDTH and all(groups) and sorted(n for g in groups for n in g)==catalog
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(WIDTH,mp_context=ctx,initializer=init_workers,initargs=(ctx.Barrier(WIDTH),)) as pool:
        jobs=[pool.submit(catalog_rank,i,path,work,[(n,charges[n]) for n in group]) for i,group in enumerate(groups)]
        reports=[j.result() for j in jobs]
        assert len({pid for _,pid,_ in reports})==WIDTH
        rows={r['component']:(r,hs) for _,_,records in reports for r,hs in records}
        assert sorted(rows)==catalog
        original=census.inspect_component
        def checked(conn,n,amount):
            assert conn is db and rows[n][0]['committed_state_charges']==amount
            return rows[n][0]
        census.inspect_component=checked
        try:
            summary=census.inspect(db,case)
        finally:
            census.inspect_component=original
        global REPLAY
        assigned=[[] for _ in range(WIDTH)]
        offset=0
        for n in catalog:
            hs=rows[n][1]
            for rank in range(WIDTH):
                items=list(zip(range((rank-offset)%WIDTH,len(hs),WIDTH),hs[(rank-offset)%WIDTH::WIDTH]))
                if items:assigned[rank].append((n,items))
            offset+=len(hs)
        config=json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])['state']
        step('census_complete',histories=offset,ci_steps=summary['totals']['late_history_steps']-offset)
        jobs=[pool.submit(replay_rank,i,work,group,config) for i,group in enumerate(assigned)]
        ranks=[j.result() for j in jobs]
        REPLAY=combine(ranks,summary,lambda *a,**k:None)
        evidence=dict(census=[dict(rank=i,pid=pid,components=len(records)) for i,pid,records in reports],
                      replay=[dict(rank=r['rank'],pid=r['pid'],histories=sum(x['histories'] for x in r['results'].values()),
                               ci_steps=sum(x['ci_steps'] for x in r['results'].values())) for r in ranks])
        with (path.parent/'ci-ranks.json').open('x') as out:json.dump(evidence,out)
    return summary


def main():
    src=inspect.getsource(resumed.scan_resumed)
    start=src.index('    totals = Counter()')
    end=src.index("    assert totals['histories']",start)
    src=src[:start]+'    totals,samples,max_mean,max_cov = take_replay()\n'+src[end:]
    resumed.inspect=run_parallel
    resumed.take_replay=lambda:REPLAY
    exec(compile(src,resumed.__file__,'exec'),resumed.__dict__)
    step('physical_inputs')
    resumed.main()


if __name__=='__main__':
    main()
