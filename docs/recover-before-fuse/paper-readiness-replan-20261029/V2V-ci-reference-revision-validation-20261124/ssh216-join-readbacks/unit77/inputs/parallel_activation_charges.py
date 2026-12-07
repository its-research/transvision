"""Check the frozen event chain once, then replay each component on exactly one process."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from types import SimpleNamespace

from replay_activation_charges import ComponentHistory, selected_handles
from scan_ci_state_charges import event_charges, file_sha

WORKERS = 16


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def readonly(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True)


def settings(db, intervals, root):
    result = []
    for interval in intervals:
        raw = (root/interval['forest_path']).read_bytes()
        select = selected_handles(raw,interval['forest_sha256'])
        if interval.get('config_from_archive') is True:
            config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        else:
            config = interval['config']
        result.append((config,select))
    return result


def distribute(db, spec, root, files, owner):
    case = spec['case']
    settings_by_interval = settings(db,spec['intervals'],root)
    events = iter(db.execute('SELECT ordinal,prediction,audit FROM events ORDER BY ordinal'))
    previous = '0'*64
    consumed = activations = 0
    for ix,interval in enumerate(spec['intervals']):
        if interval['first'] != consumed or not consumed <= interval['last'] < case['events']:
            raise ValueError('Unbound production interval')
        pin = digest(settings_by_interval[ix][0])
        for expected in range(consumed,interval['last']+1):
            ordinal,prediction,audit = next(events)
            prediction,audit = json.loads(prediction),json.loads(audit)
            commit = prediction.pop('commit_sha256')
            if (expected != ordinal or audit['configuration_sha256'] != pin or prediction['previous_commit_sha256'] != previous
                    or digest(prediction) != commit or audit['prediction_sha256'] != commit or prediction['sequence_id'] != case['sequence_id']):
                raise ValueError(f'Prediction or configuration differs at event {expected}')
            stamp = prediction['box_reference_timestamp_us']
            for row in audit['components']:
                files[owner[row['component']]].write(json.dumps([ix,ordinal,stamp,row],separators=(',',':'))+'\n')
                activations += 1
            previous,consumed = commit,consumed+1
    meta = json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0])
    if consumed != case['events'] or next(events,None) is not None or meta['prediction_sha256'] != previous:
        raise ValueError('Incomplete event or prediction chain')
    return activations


def init_rank(barrier):
    global START
    START = barrier


def replay_rank(rank, components, path, work, manifest):
    START.wait(timeout=180)
    unit = json.loads(manifest.read_bytes())
    from charge_rank_steps import RankSteps
    from charge_branch_cache import ReusedBranches as CachedComponent
    with (work/f'{rank}.jsonl').open('rb') as items:
        total=sum(1 for _ in items)
    steps=RankSteps(unit['case']['unit'],rank,total)
    histories = {}
    counts = dict.fromkeys(components,0)
    activations = retained = 0
    with closing(readonly(path)) as db, (work/f'{rank}.jsonl').open() as source:
        configs = settings(db,unit['intervals'],manifest.parent)
        for line in source:
            ix,ordinal,stamp,row = json.loads(line)
            n = row['component']
            steps.data.update(component=n,event=ordinal)
            config,select = configs[ix]
            if n not in histories:
                histories[n] = CachedComponent(db,n,config['state'],steps)
            history = histories[n]
            history.config.state = SimpleNamespace(**config['state'])
            history.check_activation(stamp,row,select,unit['intervals'][ix]['cached'])
            counts[n] += history.work.charged
            activations += 1
            steps.complete()
        assert activations==total
        steps.emit('activations_complete')
        for n in components:
            states = histories[n].work.last_order if n in histories else {}
            count = 0
            for handle,payload in db.execute(f'SELECT h,payload FROM pc{int(n)}_states'):
                if states.get(handle) != tuple(json.loads(payload)['last_order']):
                    raise ValueError(f'Unverified state for {n}/{handle}')
                count += 1
            if count != len(states):
                raise ValueError(f'Missing retained state for {n}')
            retained += count
    return dict(rank=rank,pid=os.getpid(),components=counts,activations=activations,retained=retained)


def check(path, manifest, manifest_sha, workers=WORKERS):
    assert __debug__ and file_sha(manifest)==manifest_sha
    spec=json.loads(manifest.read_bytes())
    assert file_sha(path)==spec['database_sha256']
    with tempfile.TemporaryDirectory(dir=Path('/clearml_agent_cache')) as tmp, closing(readonly(path)) as db:
        work=Path(tmp)
        catalog=[r[0] for r in db.execute('SELECT component FROM component_catalog ORDER BY component')]
        assert len(catalog)>=workers and len(set(catalog))==len(catalog)
        totals=event_charges(db,spec['case'])
        assert set(totals)<=set(catalog)
        groups=[[] for _ in range(workers)]
        loads=[0]*workers
        owner={}
        for n in sorted(catalog,key=lambda k:(-totals[k],k)):
            rank=min(range(workers),key=lambda i:(loads[i],len(groups[i]),i))
            groups[rank].append(n)
            owner[n]=rank
            loads[rank]+=totals[n]
        with ExitStack() as stack:
            streams=[stack.enter_context((work/f'{rank}.jsonl').open('x')) for rank in range(workers)]
            activations=distribute(db,spec,manifest.parent,streams,owner)
        ctx=multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(workers,mp_context=ctx,initializer=init_rank,initargs=(ctx.Barrier(workers),)) as pool:
            jobs=[pool.submit(replay_rank,rank,group,path,work,manifest) for rank,group in enumerate(groups)]
            reports=[job.result() for job in jobs]
    assert [r['rank'] for r in reports]==list(range(workers)) and len({r['pid'] for r in reports})==workers
    assert all(r['activations']>0 for r in reports) and sum(r['activations'] for r in reports)==activations
    assert all(r['components']=={n:totals[n] for n in groups[r['rank']]} for r in reports)
    assert file_sha(path)==spec['database_sha256']
    return dict(events=spec['case']['events'],component_activations=activations,state_charges=sum(totals.values()),
                retained_states=sum(r['retained'] for r in reports),full_unit_acceptance=False,
                rank_processes=[{k:r[k] for k in ('rank','pid','activations','retained')} for r in reports],
                manifest_sha256=manifest_sha,database_sha256=spec['database_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('database','manifest','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True)
    args=p.parse_args()
    with args.output.open('x') as out:
        json.dump(check(args.database,args.manifest,args.manifest_sha256),out)
