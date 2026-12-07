"""Queue the three outstanding quartets on the two subscribed A100 four-card workers."""
import argparse
import ast
import fcntl
import json
from pathlib import Path

from prepare_a100_four_unit_batch import WORKERS
from prepare_control_census import ClearML, ROOT, digest, encoded, register_derived_task, save_once
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

QUEUE='GPU4-A100'
GROUPS={'resumed':(5,23,32,35),'historical':(44,71,75,78),'mixed':(8,26,62,68)}
RECORDS=ROOT/'a100-pending-quartets-20261127'
RECORDS.mkdir(exist_ok=True)


def record(path):
    return json.loads((ROOT/path).read_bytes())


def statement(source,name):
    (node,)=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)==name]
    return ast.get_source_segment(source,node)


def registered(c,filename):
    reg=record(filename)
    t=c._api('tasks.get_by_id',{'task':reg['task']})['task']
    assert digest(t['script']['diff'].encode())==reg['source_sha256']
    return t


def placement(c):
    q,=[q for q in c._api('queues.get_all',{'page_size':200})['queues'] if q['name']==QUEUE]
    workers=c._api('workers.get_all',{})['workers']
    assert {w['id'] for w in workers if any(x['id']==q['id'] for x in w['queues'])}==set(WORKERS)
    return q


def resumed(c):
    parent=registered(c,'a100-5-23-32-35-steps16.json')
    assert parent['status']=='stopped' and not parent['execution'].get('artifacts')
    src=parent['script']['diff']
    mark='    assert worker in A100_WORKERS and len(os.sched_getaffinity(0))>=32'
    src=replace_once(src,mark,mark+"\n    import ast\n    members,=[ast.literal_eval(n.value) for n in ast.parse(CHARGE_SOURCE).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='UNITS']\n    assert PARALLEL_UNITS==tuple(sorted((*members,*map(int,REVIEWS))))")
    return parent,'PARALLEL_UNITS=(5,23,32,35)\n'+src


def dispatch(group):
    if group=='historical' and (RECORDS/'historical-optimized.json').is_file():
        from dispatch_optimized_quartet import verify_active
        return verify_active()
    if group=='mixed' and (RECORDS/'mixed-without-68-62.json').is_file():
        from move_unit62_to_216 import move
        return move()
    if group=='mixed' and (RECORDS/'mixed-without-68.json').is_file():
        from move_charge68_to_216 import move
        return move()
    c=ClearML()
    units=GROUPS[group]
    assert 80 not in units and len(set(units))==4
    ix=record('revised-coverage-index.json')
    assert set(units)<=set(ix['pending_ids'])
    if group=='resumed':
        parent,src=resumed(c)
    else:
        import pending_a100_programs as builders
        parent,src=getattr(builders,group)(c)
    compile(src,'a100_pending.py','exec')
    pin=digest(src.encode())
    name='V2V A100 pending quartet '+' '.join(map(str,units))+' '+pin[:12]
    assert ast.literal_eval(ast.parse(statement(src,'PARALLEL_UNITS')).body[0].value)==units
    require_batch(dict(name=name,script=dict(diff=src)))
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if group=='historical' and (RECORDS/'historical-optimized.json').is_file():
            from dispatch_optimized_quartet import verify_active
            return verify_active()
        q=placement(c)
        job=register_derived_task(c,parent,name,'a100_pending_'+group+'.py',src)
        reg=dict(units=list(units),queue=q['name'],queue_id=q['id'],eligible_workers=list(WORKERS),
                 task=job['id'],parent=parent['id'],source_sha256=pin,reference_sha256=ix['reference_sha256'])
        save_once(RECORDS/(group+'.json'),encoded(reg))
        if job['status']=='created':
            others=c._api('tasks.get_all',dict(name='^V2V',status=['queued','in_progress'],page_size=200,only_fields=['id','name','status']))['tasks']
            import re
            for t in others:
                if t['id']==job['id']:continue
                hits=[n for n in units if re.search(r'(?<![a-zA-Z0-9])(?:unit)?'+str(n)+r'(?![a-zA-Z0-9])',t['name'],re.I)]
                # A parallelism hint (8 or 16 processes) is not a unit identifier.
                title=re.sub(r'\b\d+[- ](?:process(?:es)?|ranks?|steps?)\b','',t['name'],flags=re.I)
                hits=[n for n in hits if re.search(r'(?<![a-zA-Z0-9])(?:unit)?'+str(n)+r'(?![a-zA-Z0-9])',title,re.I)]
                if hits:raise RuntimeError(f'Active unit overlap, inspect before submission: {t} {hits}')
            resp=c._api('tasks.enqueue',dict(task=job['id'],queue=q['id']))
            assert resp['queued']==1,resp
        live=c._api('tasks.get_by_id',dict(task=job['id']))['task']
        assert live['status'] in ('queued','in_progress','completed') and live['execution']['queue']==q['id']
        if live['status']=='queued':
            assert job['id'] in [e['task'] for e in placement(c)['entries']] or c._api('tasks.get_by_id',dict(task=job['id']))['task']['status'] in ('in_progress','completed')
        print(group,units,reg['task'],live['status'],q['name'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('group',choices=GROUPS)
    dispatch(ap.parse_args().group)
