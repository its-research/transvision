"""Run the frozen per-component direct CI procedures on disjoint archive components."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sqlite3
import time

WIDTH=12


class CatalogView:
    """Expose a single assigned component to the original complete-history verifier."""
    def __init__(self,db,component):
        self.db=db
        self.component=component

    def execute(self,query,*args):
        if query=='SELECT component FROM component_catalog':
            return self.db.execute(query+' WHERE component=?',(self.component,))
        return self.db.execute(query,*args)


def rank_job(stage,rank,rows,database,unit,events,manifest):
    import scan_ci_state_charges as charges
    import verify_late_ci_histories as late
    import direct_ci_case as direct
    from history import indexed_history
    oracle=late.ordered_history
    env=None
    if stage=='ci':
        env,_,_,_=direct.environment(direct.ROOT,manifest)
    out=[]
    previous=time.monotonic()
    done=0
    def emit(component):
        print('V2V_DIRECT_STEP',json.dumps(dict(unit=unit,stage=stage,rank=rank,pid=os.getpid(),component=component,
                                                components_done=len(out),components_total=len(rows),verified_histories=done)),flush=True)
    if stage=='ci':
        original=late.late_handles
        def counted(db,component):
            nonlocal done,previous
            for h,blob in original(db,component):
                yield h,blob
                done+=1
                if time.monotonic()-previous>=25:
                    emit(component)
                    previous=time.monotonic()
        late.late_handles=counted
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        emit(None)
        for row in rows:
            c=row['component']
            if stage=='census':
                result=charges.inspect_component(db,c,row['committed_state_charges'])
            else:
                late.ordered_history=indexed_history(db,c,oracle) if row["late_histories"] else oracle
                result=late.scan(CatalogView(db,c),dict(events=events,by_component=[row],totals=row),env)
            out.append((c,result))
            if len(out)==1 or time.monotonic()-previous>=25:
                emit(c)
                previous=time.monotonic()
        emit(None)
    return rank,os.getpid(),out


def parallel(stage,rows,db,unit,events,manifest):
    groups=[[] for _ in range(WIDTH)]
    loads=[0]*WIDTH
    weight='committed_state_charges' if stage=='census' else 'late_history_steps'
    for row in sorted(rows,key=lambda r:(-r[weight],r['component'])):
        rank=min(range(WIDTH),key=lambda i:(loads[i],len(groups[i]),i))
        groups[rank].append(row)
        loads[rank]+=row[weight]
    assert all(groups)
    # The barrier forces all eight spawned processes to participate even for sparse cases.
    ctx=get_context('spawn')
    with ProcessPoolExecutor(WIDTH,mp_context=ctx,initializer=wait_for_team,initargs=(ctx.Barrier(WIDTH),)) as pool:
        jobs=[pool.submit(rank_job,stage,i,g,db,unit,events,manifest) for i,g in enumerate(groups)]
        replies=[j.result() for j in jobs]
    assert len({r[1] for r in replies})==WIDTH
    values={}
    for i,(_,_,parts) in enumerate(replies):
        assert [c for c,_ in parts]==[r['component'] for r in groups[i]]
        values.update(parts)
    assert len(values)==len(rows)
    return values


def wait_for_team(barrier):
    barrier.wait(timeout=120)


def main():
    import scan_ci_state_charges as charges
    import verify_late_ci_histories as late
    import direct_ci_case as direct
    parser=ArgumentParser(add_help=False)
    parser.add_argument('--unit',type=int)
    parser.add_argument('--database',type=Path)
    args,_=parser.parse_known_args()
    unit=args.unit
    assert unit in (8,26) and args.database.is_absolute()
    row,=[r for r in json.loads((direct.ROOT/'direct-ci-catalog.json').read_bytes())['units'] if r['unit']==unit]
    manifest=row['production_manifest_sha256']
    original_inspect=charges.inspect
    def inspect(db,case):
        totals=charges.event_charges(db,case)
        catalog=[c for c, in db.execute('SELECT component FROM component_catalog ORDER BY component')]
        rows=[dict(component=c,committed_state_charges=totals[c]) for c in catalog]
        result=parallel('census',rows,args.database,unit,case['events'],manifest)
        original=charges.inspect_component
        def verified_component(conn,c,committed):
            assert conn is db and result[c]['committed_state_charges']==committed
            return result[c]
        charges.inspect_component=verified_component
        try:
            return original_inspect(db,case)
        finally:
            charges.inspect_component=original
    def scan(db,census,env):
        rows=census['by_component']
        assert sorted(r['component'] for r in rows)==sorted(c for c, in db.execute('SELECT component FROM component_catalog'))
        results=parallel('ci',rows,args.database,unit,census['events'],manifest)
        results=[results[r['component']] for r in rows]
        report={k:sum(r[k] for r in results) for k in ('late_histories','intermediate_CI_calls','nonpositive_intermediates',
                                                        'triggers_checked_with_independent_QR','final_states_differing_at_bit_level')}
        for k in ('max_abs_mean_error','max_abs_covariance_error'):
            report[k]=max(r[k] for r in results)
        report['sampled_trigger_witnesses']=[w for r in results for w in r['sampled_trigger_witnesses']][:12]
        return report
    charges.inspect=inspect
    late.scan=scan
    direct.main()


if __name__=='__main__':
    main()
