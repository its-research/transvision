"""Replace the queued 8/26/62/68 allocation with its original three A100 lanes."""
import ast
import fcntl
from queue_pending_a100_quartets import ClearML,ROOT,RECORDS,digest,encoded,placement,record,register_derived_task,save_once,statement
from start_revised_structure_causal import replace_once as once
from v2v_worker_batch import require_batch

REG=RECORDS/'mixed-without-68.json'


def replacement(source):
    assert digest(source.encode())=='7396bc07b40ae48ae41a0131d4a2ee4a5bb7b4ce171c5c12440b742afd1b645d'
    source=once(source,statement(source,'PARALLEL_UNITS'),'PARALLEL_UNITS=(8,26,62)')
    source=once(source,statement(source,'CHARGE_PROGRAM')+'\n','')
    source=once(source,'tuple(sorted((*DIRECT_UNITS,62,68)))','tuple(sorted((*DIRECT_UNITS,62)))')
    a=source.index("    charge={'__name__':'component_charges'}")
    b=source.index('    needed=sum(',a)
    source=source[:a]+source[b:]
    source=once(source,' for r in [*rows,spec])+FRESH_BYTES',' for r in rows)+FRESH_BYTES')
    a=source.index('        elif n==68:')
    b=source.index('        else:\n            row,=',a)
    source=source[:a]+source[b:]
    compile(source,'a100_pending_8_26_62.py','exec')
    return source


def move():
    c=ClearML()
    orig=record(RECORDS/'mixed.json')
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        parent=c._api('tasks.get_by_id',dict(task=orig['task']))['task']
        assert parent['status'] in ('queued','created') and not parent['execution'].get('artifacts')
        src=replacement(parent['script']['diff'])
        pin=digest(src.encode())
        name='V2V A100 pending 8 26 62 after unit68 moved to 216 '+pin[:12]
        require_batch(dict(name=name,script=dict(diff=src)))
        job=register_derived_task(c,parent,name,'a100_pending_8_26_62.py',src)
        q=placement(c);qid=q['id']
        old=orig['task'];new=job['id']
        entries=[e['task'] for e in q['entries']]
        assert (old in entries)==(parent['status']=='queued')
        if job['status']=='created':
            assert c._api('tasks.enqueue',dict(task=new,queue=qid))['queued']==1
        assert c._api('tasks.get_by_id',dict(task=new))['task']['status'] in ('queued','in_progress','completed')
        if old in entries:
            assert c._api('tasks.get_by_id',dict(task=old))['task']['status']=='queued'
            c._api('tasks.dequeue',dict(task=old))
        q=placement(c)
        entries=[e['task'] for e in q['entries']]
        prior=c._api('tasks.get_by_id',dict(task=old))['task']
        after=c._api('tasks.get_by_id',dict(task=new))['task']
        assert old not in entries and prior['status']=='created'
        assert (after['status']=='queued' and new in entries) or after['status'] in ('in_progress','completed')
        assert after['execution']['queue']==qid and after['script']['diff']==src
        save_once(REG,encoded(dict(units=[8,26,62],task=new,parent=old,source_sha256=pin,queue_id=qid,
                                    queue=q['name'],eligible_workers=orig['eligible_workers'],unit68_route='ssh216-charge8')))
        print('replaced',old,prior['status'],'with',new,after['status'],'position',entries.index(new)+1 if new in entries else None,flush=True)


if __name__=='__main__':move()
