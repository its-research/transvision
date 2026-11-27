"""Repeat each late history using the registered direct frozen checker without prefix reuse."""
import json
import os
import sys
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from unit77_revision_216 import DB, PIN, RUNTIME, WIDTH, indexed, sha, write


def rank_run(rank, group):
    sys.path.insert(0,str(RUNTIME))
    import direct_ci_case as direct
    import verify_late_ci_histories as late
    env, _, _, _ = direct.environment(RUNTIME,direct.PREFILTER)
    counts = dict(histories=0, ci_steps=0, nonbitwise=0, nonpositive=0)
    def observe(_):
        counts['nonpositive'] += 1
    with closing(indexed(DB)) as db:
        cfg = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])['state']
        for component, handles in group:
            for handle in handles:
                history = late.ordered_history(db,component,handle)
                stored = db.execute(f'SELECT payload FROM pc{component}_states WHERE h=?',(handle,)).fetchone()[0]
                _, _, exact = late.replay_one(history,json.loads(stored),cfg,env,observe)
                counts['histories'] += 1
                counts['ci_steps'] += len(history)-1
                counts['nonbitwise'] += int(not exact)
            write(f'control-rank-{rank}-step.json',dict(component=component,rank=rank,**counts))
    return dict(rank=rank,pid=os.getpid(),counts=counts)


def main():
    sys.path.insert(0,str(RUNTIME))
    import verify_late_ci_histories as late
    groups=[[] for _ in range(WIDTH)]
    with closing(indexed(DB)) as db:
        for c, in db.execute('SELECT component FROM component_catalog ORDER BY component'):
            handles=[h for h,_ in late.late_handles(db,c)]
            for rank in range(WIDTH):
                if handles[rank::WIDTH]:
                    groups[rank].append((c,handles[rank::WIDTH]))
    with ProcessPoolExecutor(WIDTH,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(rank_run,i,g) for i,g in enumerate(groups)]
        results=[j.result() for j in jobs]
    assert len({r['pid'] for r in results})==WIDTH and sha(DB)==PIN
    counts={k:sum(r['counts'][k] for r in results) for k in results[0]['counts']}
    write('direct-frozen-control.json',dict(unit=77,database_sha256=PIN,counts=counts,ranks=results,
          frozen_checker_sha256=sha(RUNTIME/'verify_late_ci_histories.py')))
    print(counts,flush=True)


if __name__=='__main__':
    main()
