"""Register the isolated unit 77 restart from its qualified four-process program."""
import ast
import json

from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from historical_worker_placement import checked_program


def main():
    cutover = ROOT.parent/'V2V-fresh-state-multicore-20261125'
    row, = [r for r in json.loads((cutover/'cutover-tasks.json').read_bytes())['batches']
            if r['units']==[5,23,32,77]]
    c = ClearML()
    parent = c.get_task(row['task'])
    src = (cutover/row['script']).read_text()
    assert parent['script']['diff']==src and digest(src.encode())==row['source_sha256']
    assert parent['status']=='stopped'
    assert 'unit77-independent-fresh_state' not in {a['key'] for a in parent['execution']['artifacts']}
    tree = ast.parse(src)
    specs, = [x for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='SPECS']
    unit, = [s for s in ast.literal_eval(specs.value) if s['unit']==77]
    old = ast.get_source_segment(src,specs)
    assert src.count(old)==1
    src = src.replace(old,'SPECS='+repr([unit]))
    guard, = [line.strip() for line in src.splitlines() if line.strip().startswith('assert worker in (')]
    workers = ast.literal_eval(guard.removeprefix('assert worker in ').removesuffix(' and not sys.flags.optimize'))
    assert src.count(guard)==1
    src = src.replace(guard,'assert worker in '+repr(workers)+' and not sys.flags.optimize')
    src = checked_program(src,workers)
    pin = digest(src.encode())
    task = register_derived_task(c,parent,'V2V unit77 independent four-process restart '+pin[:14],
                                 'unit77_fresh_restart.py',src)
    save_once(cutover/'unit77-fresh-restart.json',encoded(dict(unit=77,task=task['id'],parent=parent['id'],
        parent_sha256=row['source_sha256'],source_sha256=pin)))
    print(task['id'],task['status'],flush=True)
    if task['status']=='created':
        print('queue',enqueue_on_idle_four(c,task['id'],pool_hosts={'GPU4-3090':'10.100.34.27-3090',
              'GPU4-5090':'10.100.34.130-5090','GPU4-A100':'10.100.34.18-A100'}),flush=True)


if __name__=='__main__':
    main()
