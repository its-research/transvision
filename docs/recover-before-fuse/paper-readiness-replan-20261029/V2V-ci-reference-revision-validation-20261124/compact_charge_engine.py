"""Reconcile every activation with the frozen archive using component-local state."""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import islice
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from charge_branch_cache import ReusedBranches
from charge_rank_steps import RankSteps
from compact_charge_history import CompactHistory
import parallel_activation_charges as frozen
from quartet_resources import apply_limit

WIDTH = 16


class Spools:
    def __init__(self, work, catalog):
        self.work = work
        self.opened = OrderedDict()
        self.stats = {n:[0,0,0,0] for n in catalog}

    def __getitem__(self, n):
        self.component = n
        return self

    def write(self, line):
        n = self.component
        _,_,_,row = json.loads(line)
        assert row['component'] == n
        stats = self.stats[n]
        stats[0] += 1
        cost = (1 if row['expired_output_only'] else 1+len(row['branches'])*row['nodes'])+row['state_updates']
        stats[1] += cost
        if stats[0]<=16:
            stats[2] += cost
            stats[3] += row['state_updates']
        if n not in self.opened:
            if len(self.opened) == 32:
                self.opened.popitem(last=False)[1].close()
            self.opened[n] = (self.work/f'c{n}.jsonl').open('a')
        self.opened.move_to_end(n)
        self.opened[n].write(line)

    def close(self):
        for stream in self.opened.values():
            stream.close()


def prepare(db, spec, manifest, work):
    catalog = [row[0] for row in db.execute('SELECT component FROM component_catalog ORDER BY component')]
    assert len(catalog)==len(set(catalog)) and len(catalog)>=WIDTH
    charges = frozen.event_charges(db,spec['case'])
    assert set(charges)<=set(catalog)
    with closing(Spools(work,catalog)) as spools:
        activations = frozen.distribute(db,spec,manifest.parent,spools,{n:n for n in catalog})
    groups = [[] for _ in range(WIDTH)]
    loads = [0]*WIDTH
    for n in sorted(catalog,key=lambda n:(-spools.stats[n][1],n)):
        i = min(range(WIDTH),key=lambda i:(loads[i],len(groups[i]),i))
        groups[i].append(n)
        loads[i] += spools.stats[n][1]
    counts = {n:spools.stats[n][0] for n in catalog}
    assert sum(counts.values())==activations and all(sum(counts[n] for n in group)>0 for group in groups)
    eligible = sorted((n for n in catalog if counts[n]>=16 and spools.stats[n][3]>0),
                      key=lambda n:(spools.stats[n][2],n))
    # A representative archive prefix keeps the old scalar implementation bounded.
    # Every heavy component is still checked in full during the sixteen-lane replay.
    sample = eligible[len(eligible)//2]
    return dict(groups=groups,counts=counts,charges={n:charges[n] for n in catalog},
                activations=activations,sample=sample,loads=loads)


def watermark():
    return {key:int(value.split()[0])*1024 for key,value in
            (line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines())
            if key in ('VmHWM','VmPeak','VmRSS')}


def control(mode,db,spec,manifest,work,plan):
    configs = frozen.settings(db,spec['intervals'],manifest.parent)
    n = plan['sample']
    witness = []
    history = None
    start = time.perf_counter()
    cpu = time.process_time()
    silent = SimpleNamespace(visit=lambda key:None)
    with (work/f'c{n}.jsonl').open() as source:
        for ix,event,stamp,row in map(json.loads,islice(source,16)):
            state,select = configs[ix]
            if history is None:
                cls = ReusedBranches if mode=='old' else CompactHistory
                history = cls(db,n,state['state'],silent)
            history.config.state = SimpleNamespace(**state['state'])
            selected = []
            if not row['expired_output_only']:
                h = row['output_handle']
                selected = list(select(history,h,stamp) if mode=='old' else
                                history.roots(h,stamp,select,include_materialized=True))
            history.check_activation(stamp,row,select,spec['intervals'][ix]['cached'])
            witness.append((event,history.work.charged,selected))
    assert any(w[1] for w in witness) and any(w[2] for w in witness)
    proof = frozen.digest([witness,sorted(history.work.last_order.items())])
    return dict(proof=proof,component=n,activations=len(witness),charges=sum(w[1] for w in witness),
                wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,**watermark())


def initialize(barrier,limit):
    global gate
    apply_limit(limit)
    gate = barrier


def rank_job(rank,group,counts,charges,work,manifest):
    gate.wait(timeout=180)
    spec = json.loads(manifest.read_bytes())
    total = sum(counts[str(n)] for n in group)
    steps = RankSteps(spec['case']['unit'],rank,total)
    retained = charged = 0
    with closing(frozen.readonly(work/'sequence.sqlite')) as db:
        db.execute('PRAGMA cache_size=-2048')
        configs = frozen.settings(db,spec['intervals'],manifest.parent)
        for n in group:
            history = None
            count = amount = found = 0
            if counts[str(n)]:
                with (work/f'c{n}.jsonl').open() as source:
                    for line in source:
                        ix,event,stamp,row = json.loads(line)
                        state,select = configs[ix]
                        assert row['component']==n
                        steps.data.update(component=n,event=event)
                        if history is None:
                            history = CompactHistory(db,n,state['state'],steps)
                        history.config.state = SimpleNamespace(**state['state'])
                        history.check_activation(stamp,row,select,spec['intervals'][ix]['cached'])
                        amount += history.work.charged
                        count += 1
                        steps.complete()
            states = history.work.last_order if history else {}
            for h,payload in db.execute(f'SELECT h,payload FROM pc{n}_states'):
                if states.get(h)!=tuple(json.loads(payload)['last_order']):
                    raise ValueError(f'Unverified state {n}/{h}')
                found += 1
            assert found==len(states) and count==counts[str(n)] and amount==charges[str(n)]
            charged += amount
            retained += found
            del states
            if history:
                history.release()
                del history
            gc.collect()
    assert steps.data['activations']==total
    steps.emit('activations_complete')
    return dict(rank=rank,pid=os.getpid(),activations=total,retained=retained,state_charges=charged,
                components=group,**watermark())


def main():
    mode,raw,ms,folder,pin,limit = sys.argv[1:]
    dbpath,manifest,work = Path(raw),Path(ms),Path(folder)
    assert __debug__ and frozen.file_sha(manifest)==pin
    spec = json.loads(manifest.read_bytes())
    output = work/(mode+'.json')
    if mode=='prepare':
        assert frozen.file_sha(dbpath)==spec['database_sha256']
        with closing(frozen.readonly(dbpath)) as db:
            result = prepare(db,spec,manifest,work)
    else:
        plan = json.loads((work/'prepare.json').read_bytes())
        if mode in ('old','new'):
            with closing(frozen.readonly(dbpath)) as db:
                result = control(mode,db,spec,manifest,work,plan)
        elif mode=='full':
            ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(WIDTH,mp_context=ctx,initializer=initialize,
                                     initargs=(ctx.Barrier(WIDTH),int(limit))) as pool:
                jobs = [pool.submit(rank_job,i,group,plan['counts'],plan['charges'],work,manifest)
                        for i,group in enumerate(plan['groups'])]
                ranks = [job.result() for job in jobs]
            assert [r['rank'] for r in ranks]==list(range(WIDTH)) and len({r['pid'] for r in ranks})==WIDTH
            assert [r['components'] for r in ranks]==plan['groups']
            assert all(r['activations']>0 for r in ranks) and sum(r['activations'] for r in ranks)==plan['activations']
            assert sum(r['state_charges'] for r in ranks)==sum(plan['charges'].values())
            assert frozen.file_sha(dbpath)==spec['database_sha256']
            result = dict(events=spec['case']['events'],component_activations=plan['activations'],
                          retained_states=sum(r['retained'] for r in ranks),state_charges=sum(plan['charges'].values()),
                          full_unit_acceptance=False,manifest_sha256=pin,database_sha256=spec['database_sha256'],
                          rank_processes=ranks)
        else:
            raise ValueError(mode)
    with output.open('x') as dest:
        json.dump(result,dest)
    if mode!='full':
        print('CHARGE_STAGE',spec['case']['unit'],mode,
              result if mode!='prepare' else dict(activations=result['activations'],sample=result['sample']),flush=True)


if __name__=='__main__':
    main()
