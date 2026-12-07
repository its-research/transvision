"""Independent recursive QR and frozen CI comparisons with every archived late state."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile
import time
import zipfile

INPUT=Path('/inputs')
OUT=Path('/result')
WORK=Path('/clearml_agent_cache')
NPROC=8


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,p)


def database(path):
    return sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)


def prepare(row,stage):
    n=row['unit']
    prior=INPUT/(f'unit{n}-prior.json' if n==53 else f'unit{n}-prior.json.gz')
    assert sha(prior)==row['prior_sha']
    if n==53:
        terminal=INPUT/'unit53-terminal.json'
        assert sha(terminal)==row['prior_terminal_sha']
        assert json.loads(terminal.read_bytes())['files']['unit53-resumed-ci-review.json']==row['prior_sha']
    arc=INPUT/f'unit{n}.tar.gz'
    pin=row['database']; db=WORK/'archive.sqlite'
    assert arc.stat().st_size==row['archive']['bytes'] and sha(arc)==row['archive']['sha256']
    with tarfile.open(arc,'r|gz') as ar:
        found=False
        for item in ar:
            if item.name!=pin['member']: continue
            assert not found and item.isfile() and item.size==pin['bytes']
            with ar.extractfile(item) as source, db.open('xb') as out:
                shutil.copyfileobj(source,out,1024**2)
            found=True
        assert found
    assert db.stat().st_size==pin['bytes'] and sha(db)==pin['sha256']
    packed=INPUT/'runtime.zip';assert sha(packed)==stage['package_sha']
    root=WORK/'runtime';root.mkdir()
    with zipfile.ZipFile(packed) as z:
        assert sorted(z.namelist())==sorted(stage['files'])
        for name,p in stage['files'].items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            raw=z.read(name);assert len(raw)==p['bytes'] and hashlib.sha256(raw).hexdigest()==p['sha256']
            dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    return root,db


def history_order(handle,links,angles):
    chain=[]
    while True:
        parent,depth,root=links[handle]; i=depth-1
        chain.append(i)
        if parent is None:break
        assert links[parent][1]<depth and links[parent][2]==root
        handle=parent
    chain.sort(key=angles.__getitem__)
    assert len(chain)>1 and all(angles[a]<angles[b] for a,b in zip(chain,chain[1:]))
    return chain


def rank_run(unit,rank,root,dbfile,manifest,groups,tolerance):
    sys.path.insert(0,str(root))
    import direct_ci_case as direct
    import verify_late_ci_histories as late
    import numpy as np
    env,blas,_,_=direct.environment(root,manifest)
    assert len(blas)==1 and blas[0]['sha256']=='9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5'
    assert all(i['threads']==1 for i in blas[0]['interfaces'])
    atol,rtol=tolerance['atol'],tolerance['rtol']
    assert atol==rtol==1e-8
    dest=OUT/f'unit{unit}'; counts=dict(histories=0,ci_steps=0,evaluated_prefix_steps=0,
        frozen_archive_nonbitwise=0,qr_archive_nonbitwise=0,archive_outside_tolerance=0,
        intermediate_outside_tolerance=0,nonpositive_or_branch_disagreement=0)
    peaks={}; first_residual=None; by_component={}
    def compare(kind,actual,expected):
        assert actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
        diff=np.abs(actual-expected)
        ratios=diff/(atol+rtol*np.abs(expected))
        flat=int(np.argmax(ratios)); ratio=float(ratios.flat[flat])
        if kind not in peaks or ratio>peaks[kind]['fraction_of_tolerance']:
            peaks[kind]=dict(fraction_of_tolerance=ratio,abs_error=float(diff.flat[flat]),index=list(map(int,np.unravel_index(flat,diff.shape))),
                             computed=float(actual.flat[flat]),reference=float(expected.flat[flat]),component=c,handle=handle,step=step)
        return ratio>1
    def tick(status):
        write(dest/f'rank-{rank}-progress.json',dict(unit=unit,rank=rank,pid=os.getpid(),status=status,
            component=c,unix_ns=time.time_ns(),**counts))
    c=None;tick('started');last=0
    with closing(database(dbfile)) as db:
        cfg=json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])['state']
        assert cfg['ci_weight']==.5 and cfg['process_noise']==.1
        for c,handles in groups:
            links={h:(p,d,r) for h,p,d,r in db.execute(f'SELECT h,previous_root,depth,root FROM pc{c}_prefixes')}
            raw={};order={};arrays={};nodes=set()
            for i,stamp,s,name,b in db.execute(f'SELECT i,state_us,source,node_id,raw FROM pc{c}_observations'):
                obj=json.loads(b); assert (stamp,s,name)==(obj['state_us'],obj['node']['source_id'],obj['node']['node_id'])
                assert name not in nodes;nodes.add(name)
                raw[i]=obj;order[i]=(stamp,s,name)
                m=np.asarray(obj['mean'],dtype=np.float64);v=np.asarray(obj['covariance'],dtype=np.float64)
                assert m.shape==(9,) and v.shape==(9,9) and np.isfinite(m).all() and np.isfinite(v).all() and (m[3:6]>0).all()
                arrays[i]=(m,v)
            cache={}; tokens=0;component_steps=0
            for ordinal,handle in enumerate(handles):
                chain=history_order(handle,links,order)
                if ordinal==0:
                    assert [raw[i] for i in chain]==late.ordered_history(db,c,handle)
                first=prev=chain[0];m,v=arrays[first];q,w=m,v;token=-(first+1)
                for step,i in enumerate(chain[1:],1):
                    key=(token,i)
                    item=cache.get(key)
                    if item is None:
                        dt=(order[i][0]-order[prev][0])/1e6
                        assert dt>=0
                        b,B=arrays[i]
                        a,A=env['propagate'](m,v,dt,cfg['process_noise'])
                        m,v=env['ci'](a,A,b,B,.5)
                        x,X=env['propagate'](q,w,dt,cfg['process_noise'])
                        q,w=late.linear_qr(np,x,X,b,B,.5)
                        bad_m=compare('recursive_frozen_qr_mean',m,q);bad_v=compare('recursive_frozen_qr_covariance',v,w)
                        branch=bool(np.any(m[3:6]<=0) or np.any(q[3:6]<=0))
                        tokens+=1
                        item=(tokens,m,v,q,w,bad_m or bad_v,branch)
                        cache[key]=item
                        counts['evaluated_prefix_steps']+=1
                    token,m,v,q,w,bad,branch=item
                    counts['intermediate_outside_tolerance']+=int(bad)
                    counts['nonpositive_or_branch_disagreement']+=int(branch)
                    prev=i
                saved=json.loads(db.execute(f'SELECT payload FROM pc{c}_states WHERE h=?',(handle,)).fetchone()[0])
                sm=np.asarray(saved['mean']);sv=np.asarray(saved['covariance'])
                assert sm.shape==(9,) and sv.shape==(9,9) and np.all(sm[3:6]>0)
                frozen=(m.tobytes()!=sm.tobytes() or v.tobytes()!=sv.tobytes())
                qr=(q.tobytes()!=sm.tobytes() or w.tobytes()!=sv.tobytes())
                failures=[compare(k,a,b) for k,a,b in [('frozen_archive_mean',m,sm),('frozen_archive_covariance',v,sv),
                           ('qr_archive_mean',q,sm),('qr_archive_covariance',w,sv)]]
                if frozen and first_residual is None:
                    first_residual=dict(component=c,handle=handle,history_steps=len(chain)-1,mean_abs=float(np.max(abs(m-sm))),
                                        covariance_abs=float(np.max(abs(v-sv))))
                counts['frozen_archive_nonbitwise']+=int(frozen);counts['qr_archive_nonbitwise']+=int(qr)
                counts['archive_outside_tolerance']+=int(any(failures))
                counts['histories']+=1; counts['ci_steps']+=len(chain)-1;component_steps+=len(chain)-1
                if len(cache)>8192: cache.clear();tokens=0
                if time.monotonic()-last>=20:
                    tick('running');last=time.monotonic()
            by_component[c]=[len(handles),component_steps]
    tick('complete')
    rec=dict(rank=rank,pid=os.getpid(),counts=counts,peaks=peaks,first_residual=first_residual,
             by_component=by_component,blas=blas)
    write(dest/f'rank-{rank}-result.json',rec)
    return rec


def run(n):
    stage=json.loads((INPUT/'stage.json').read_bytes());row,=[r for r in stage['units'] if r['unit']==n]
    dec=INPUT/'decision.json';assert sha(dec)==stage['decision_sha']
    dest=OUT/f'unit{n}';dest.mkdir()
    root,db=prepare(row,stage);sys.path.insert(0,str(root))
    import verify_late_ci_histories as late
    groups=[[] for _ in range(NPROC)]
    with closing(database(db)) as conn:
        for c, in conn.execute('SELECT component FROM component_catalog ORDER BY component'):
            handles=[h for h,_ in late.late_handles(conn,c)]
            assert len(handles)==len(set(handles))
            for rank in range(NPROC):
                assigned=handles[rank::NPROC]
                if assigned:groups[rank].append((c,assigned))
    assert all(groups) and sum(len(hs) for grp in groups for c,hs in grp)==row['histories']
    write(dest/'start.json',dict(unit=n,workers=NPROC,assignments=[sum(len(hs) for _,hs in g) for g in groups],
                                database_sha256=row['database']['sha256'],unix_ns=time.time_ns()))
    with ProcessPoolExecutor(NPROC,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(rank_run,n,i,root,db,row['manifest'],g,json.loads(dec.read_bytes())['trace_tolerance']) for i,g in enumerate(groups)]
        results=[j.result() for j in jobs]
    assert len({r['pid'] for r in results})==NPROC and [r['rank'] for r in results]==list(range(NPROC))
    counts={k:sum(r['counts'][k] for r in results) for k in results[0]['counts']}
    assert counts['histories']==row['histories'] and counts['ci_steps']==row['steps'] and sha(db)==row['database']['sha256']
    for g,r in zip(groups,results):
        assert {str(c):len(h) for c,h in g}=={str(c):v[0] for c,v in r['by_component'].items()}
    ok=all(counts[k]==0 for k in ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement'))
    out=dict(unit=n,workers=NPROC,reference_sha=stage['decision_sha'],database_sha256=row['database']['sha256'],
             archive=row['archive'],prior_sha=row['prior_sha'],prior_task=row['prior_task'],prior_nonbitwise=row['prior_differing'],
             tolerance=json.loads(dec.read_bytes())['trace_tolerance'],counts=counts,within_registered_tolerance=ok,
             prior_nonbitwise_count_reproduced=counts['frozen_archive_nonbitwise']==row['prior_differing'],
             formal_acceptance=False,rank_receipts={str(i):sha(dest/f'rank-{i}-result.json') for i in range(NPROC)},
             peaks={k:max((r['peaks'][k] for r in results),key=lambda p:p['fraction_of_tolerance']) for k in results[0]['peaks']},
             program_sha=sha(Path(__file__)),stage_sha=sha(INPUT/'stage.json'),completed_ns=time.time_ns())
    write(dest/'roundoff-review.json',out)

if __name__=='__main__':run(int(sys.argv[1]))
