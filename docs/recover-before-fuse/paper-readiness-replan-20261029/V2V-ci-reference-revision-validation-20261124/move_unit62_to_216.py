"""Keep the 8/26 A100 lanes after assigning the unit 62 fresh-state check to 216."""
import fcntl

from queue_pending_a100_quartets import ClearML, RECORDS, ROOT, digest, encoded, placement, record, register_derived_task, save_once, statement
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

REG = RECORDS/'mixed-without-68-62.json'


def source(parent):
    assert digest(parent.encode())=='ccf055ba0b32bed6e52f990f0bde30f067f59bdef387ae86b9d4cdeac2e50665'
    code=replace_once(parent,statement(parent,'PARALLEL_UNITS'),'PARALLEL_UNITS=(8,26)')
    code=replace_once(code,'tuple(sorted((*DIRECT_UNITS,62)))','tuple(DIRECT_UNITS)')
    code=replace_once(code,"    assert SPECS[0]['unit']==62 and len(SPECS)==1\n",'')
    code=replace_once(code,' for r in rows)+FRESH_BYTES',' for r in rows)')
    a=code.index('        if n==62:')
    b=code.index("        print('V2V_UNIT_FINISH'",a)
    keep=code[code.index('            row,=',a):b]
    code=code[:a]+''.join(line[4:] for line in keep.splitlines(True))+code[b:]
    # The pair no longer needs the parent's source bundle for fresh-state acceptance.
    code=code[:code.index(statement(code,'ORACLES'))]+code[code.index('\ndef main():\n')+1:]
    code=replace_once(code,statement(code,'FRESH_BYTES')+'\n','')
    compile(code,'a100_pending_8_26.py','exec')
    return code


def move():
    c=ClearML()
    def status(tid):
        return c._api('tasks.get_by_id',dict(task=tid))['task']
    parent_reg=record(RECORDS/'mixed-without-68.json')
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        direct_route = ROOT/'unit8-26-direct-216'/'placement.json'
        if direct_route.is_file():
            owner = record(direct_route)
            assert owner['units'] == [8,26] and owner['source_task'] == record(REG)['task']
            print('Direct CI pair assigned to',owner['worker'],flush=True)
            return
        prior=status(parent_reg['task'])
        assert prior['status'] in ('queued','created') and not prior['execution'].get('artifacts')
        program=source(prior['script']['diff'])
        pin=digest(program.encode())
        name='V2V A100 pending 8 26 after unit62 moved to 216 '+pin[:12]
        require_batch(dict(name=name,script=dict(diff=program)))
        new=register_derived_task(c,prior,name,'a100_pending_8_26.py',program)
        q=placement(c)
        old_id,new_id=prior['id'],new['id']
        if new['status']=='created':
            assert c._api('tasks.enqueue',dict(task=new_id,queue=q['id']))['queued']==1
        if prior['status']=='queued':
            assert status(old_id)['status']=='queued'
            c._api('tasks.dequeue',dict(task=old_id))
        ids=[r['task'] for r in placement(c)['entries']]
        final=status(new_id)
        assert status(old_id)['status']=='created' and old_id not in ids
        assert final['script']['diff']==program and final['execution']['queue']==q['id']
        assert (final['status']=='queued' and new_id in ids) or final['status'] in ('in_progress','completed')
        save_once(REG,encoded(dict(units=[8,26],task=new_id,parent=old_id,queue=q['name'],queue_id=q['id'],
                                   eligible_workers=parent_reg['eligible_workers'],source_sha256=pin,unit62_route='ssh216-cpu16',unit68_route=parent_reg['unit68_route'])))
        print(new_id,final['status'],'position',ids.index(new_id)+1 if new_id in ids else None,flush=True)


if __name__=='__main__':
    move()
