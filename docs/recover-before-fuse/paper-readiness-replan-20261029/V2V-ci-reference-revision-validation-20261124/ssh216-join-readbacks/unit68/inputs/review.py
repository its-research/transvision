"""Check every retained component, independently compare each late CI trajectory, and bind the charge receipt."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import json
import os
import sqlite3
import sys
import time

import charge68_index as idx

RUNTIME=Path('/clearml_agent_cache/runtime')
sys.path.insert(0,str(RUNTIME))
DB=idx.DB
OUT=Path('/result')
INPUT=Path('/inputs')
CHARGE=Path('/charge/result/unit68-activation-charges.json')
DECISION=INPUT/'decision.json'


def ready(barrier):
    barrier.wait(timeout=180)


def check_rank(rank,components,manifest,tolerance):
    import roundoff_216 as qr
    import verify_late_ci_histories as late
    from scan_ci_state_charges import inspect_component
    qr.database=idx.indexed
    rows={}
    groups=[]
    path=OUT/f'steps/rank-{rank}.jsonl'
    with path.open('x',buffering=1) as log, closing(idx.indexed(DB)) as db:
        def step(component,state):
            log.write(json.dumps(dict(unit=68,rank=rank,pid=os.getpid(),phase=state,component=component,
                components_done=len(rows),components_total=len(components),unix_ns=time.time_ns()))+'\n')
        step(None,'start')
        for c,committed in components:
            row=inspect_component(db,c,committed)
            assert db.execute(f'SELECT c.i FROM pc{c}_observations c LEFT JOIN main.observations o ON o.node_id=c.node_id WHERE o.i IS NULL OR o.raw IS NOT c.raw LIMIT 1').fetchone() is None
            handles=[h for h,_ in late.late_handles(db,c)]
            assert len(set(handles))==len(handles)==row['late_histories']
            rows[c]=row
            if handles:groups.append((c,handles))
            step(c,'component_verified')
        result=qr.rank_run(68,rank,RUNTIME,DB,manifest,groups,tolerance)
        for c,row in rows.items():
            h,s=result['by_component'].get(c,(0,0))
            assert h==row['late_histories'] and h+s==row['late_history_steps']
        step(None,'complete')
        log.flush()
        os.fdatasync(log.fileno())
    return dict(rank=rank,pid=os.getpid(),rows=rows,counts=result['counts'])


def main():
    import direct_ci_case as direct
    from scan_ci_state_charges import event_charges
    from resumed_ci_case import scan_resumed
    import compare_retired_prefix_lookup as lookup
    assert __debug__ and sys.version_info[:2]==(3,12)
    spec=json.loads((Path('/charge/inputs')/'unit68.json').read_bytes())
    charge=json.loads(CHARGE.read_bytes())
    assert idx.sha(CHARGE)=='fc8574edc396410d3710d718e0984cc1a97de08a6b0aa29e8ae1d310b3646f45'
    assert idx.sha(DB)==idx.PIN==charge['database_sha256'] and spec['archive']==charge['archive']
    index=json.loads(Path('/charge/result/index-readback.json').read_bytes())
    assert idx.sha(Path('/charge/result/index-readback.json'))==charge['index_readback_sha256']
    assert idx.sha(idx.INDEX)==index['auxiliary_sha256'] and index['database_sha256']==idx.PIN
    dec=json.loads(DECISION.read_bytes())
    for k,pin in dec['sources'].items():assert idx.sha(RUNTIME/k)==pin
    (OUT/'steps').mkdir(exist_ok=True)
    (OUT/'unit68').mkdir(exist_ok=True)
    env,blas,witnesses,physical=direct.environment(RUNTIME,direct.PREFILTER)
    assert set(witnesses)=={'34','43'} or set(witnesses)=={34,43}
    with closing(idx.indexed(DB)) as db:
        costs=event_charges(db,spec['case'])
        catalog=[c for c, in db.execute('SELECT component FROM component_catalog ORDER BY component')]
    groups=[[] for _ in range(8)]
    load=[0]*8
    for c in sorted(catalog,key=lambda c:(-costs[c],c)):
        i=min(range(8),key=lambda i:(load[i],len(groups[i]),i))
        groups[i].append((c,costs[c]))
        load[i]+=costs[c]
    assert all(groups) and sum(load)==charge['state_charges']
    print('CI start, components',len(catalog),'workers',8,flush=True)
    ctx=get_context('spawn')
    with ProcessPoolExecutor(8,mp_context=ctx,initializer=ready,initargs=(ctx.Barrier(8),)) as pool:
        jobs=[pool.submit(check_rank,i,g,direct.PREFILTER,dec['trace_tolerance']) for i,g in enumerate(groups)]
        reports=[j.result() for j in jobs]
    assert len({r['pid'] for r in reports})==8 and [r['rank'] for r in reports]==list(range(8))
    all_rows={c:row for r in reports for c,row in r['rows'].items()}
    assert set(all_rows)==set(catalog) and sum(len(r['rows']) for r in reports)==len(catalog)
    assert sum(row['retained_states'] for row in all_rows.values())==charge['retained_states']
    counts={k:sum(r['counts'][k] for r in reports) for k in reports[0]['counts']}
    print('Recursive QR completed',counts,flush=True)
    # The serial frozen verifier reconstructs histories independently using recursive SQL.
    with closing(idx.indexed(DB)) as db:
        baseline=scan_resumed(db,spec,charge,env,physical)
    assert baseline['late_histories']==counts['histories'] and baseline['logical_late_ci_steps']==counts['ci_steps']
    assert baseline['non_bitwise_final_states']==counts['frozen_archive_nonbitwise']
    assert baseline['nonpositive_logical_steps']==counts['nonpositive_or_branch_disagreement']
    print('Frozen original verifier completed',baseline['late_histories'],baseline['logical_late_ci_steps'],flush=True)
    with closing(sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        bench=lookup.benchmark(db,16)
    bench.update(unit=68,database_sha256=idx.PIN,code_sha256=idx.sha(INPUT/'compare_retired_prefix_lookup.py'))
    idx.write('retired-prefix-lookup.json',bench)
    assert idx.sha(DB)==idx.PIN
    result=dict(unit=68,host='lbin-LEGION-REN7000K-26IOB',archive=spec['archive'],database_sha256=idx.PIN,
        reference_sha256=idx.sha(DECISION),charge_sha256=idx.sha(CHARGE),workers=8,components=len(catalog),
        retained_states=charge['retained_states'],counts=counts,frozen=baseline,witnesses=witnesses,blas=blas,
        ranks=[dict(rank=r['rank'],pid=r['pid'],components=len(r['rows']),sha256=idx.sha(OUT/f"unit68/rank-{r['rank']}-result.json"),
                    steps_sha256=idx.sha(OUT/f"steps/rank-{r['rank']}.jsonl")) for r in reports],
        retired_prefix_lookup_sha256=idx.sha(OUT/'retired-prefix-lookup.json'),
        reference_applicable=baseline['requires_recursive_replay'] is False and all(counts[k]==0 for k in
            ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement')))
    idx.write('unit68-ci-review.json',result)
    print('revised CI result',result['reference_applicable'],flush=True)


if __name__=='__main__':main()
