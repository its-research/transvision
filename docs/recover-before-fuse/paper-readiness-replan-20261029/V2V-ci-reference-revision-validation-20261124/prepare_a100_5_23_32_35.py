"""Combine three independent charge replays with one independent numerical review."""
import ast
import base64
import gzip
import inspect
import json
from collect_revised_coverage import CoverageReader, ROOT
from prepare_control_census import digest, encoded, register_derived_task, save_once
from prepare_resumed_activation_task import source as activation_source, FOUR_UNIT_BATCH
from prepare_a100_four_unit_batch import WORKERS
from start_revised_structure_causal import replace_once

CHARGE_UNITS=(5,23,32)
ORIGINAL='f866eeda5b1d453f8b61399e3a2cef48'
REFERENCE='920921ebe9cc49e49d50320609a58e8a'
RECORD=ROOT/'a100-5-23-32-35-steps16.json'
ENTRY='a100_5_23_32_35.py'


def assignment(src,name):
    n,=[n for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)==name]
    return ast.get_source_segment(src,n)


def logged_charge_engine():
    parallel=(ROOT/'parallel_activation_charges.py').read_text()
    parallel=replace_once(parallel,'    histories = {}',"""    from charge_rank_steps import CachedComponent, RankSteps
    with (work/f'{rank}.jsonl').open('rb') as items:
        total=sum(1 for _ in items)
    steps=RankSteps(unit['case']['unit'],rank,total)
    histories = {}""")
    parallel=replace_once(parallel,"            n = row['component']\n            config,select", "            n = row['component']\n            steps.data.update(component=n,event=ordinal)\n            config,select")
    parallel=replace_once(parallel,"histories[n] = ComponentHistory(db,n,config['state'])","histories[n] = CachedComponent(db,n,config['state'],steps)")
    start=parallel.index('            if activations == 1 or time.monotonic()')
    end=parallel.index('        for n in components:',start)
    parallel=parallel[:start]+"            steps.complete()\n        assert activations==total\n        steps.emit('activations_complete')\n"+parallel[end:]
    parallel=replace_once(parallel,'    started = time.monotonic()\n','')
    return parallel


def charge_lane():
    src=activation_source(FOUR_UNIT_BATCH)
    original,=ast.parse(assignment(activation_source(CHARGE_UNITS),'FILES')).body
    files=ast.literal_eval(original.value)
    parallel=logged_charge_engine()
    for name,body in [('parallel_activation_charges.py',parallel),('charge_rank_steps.py',(ROOT/'charge_rank_steps.py').read_text())]:
        compile(body,name,'exec')
        files[name]=(digest(body.encode()),base64.b64encode(gzip.compress(body.encode(),mtime=0)).decode())
    for name,val in [('FILES',files),('WORKERS',WORKERS),('UNITS',CHARGE_UNITS)]:
        src=replace_once(src,assignment(src,name),f'{name} = {val!r}')
    return replace_once(src,'    task = Task.init()','    task = shared_task')


def run_batch():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    task=Task.init()
    worker=Task.get_task(task_id=task.id).data.last_worker
    assert worker in A100_WORKERS and len(os.sched_getaffinity(0))>=32
    lock=Lock()
    class SharedTask:
        id=task.id
        def upload_artifact(self,*args,**kwargs):
            with lock:return task.upload_artifact(*args,**kwargs)
        def flush(self,**kwargs):
            with lock:return task.flush(**kwargs)
    global shared_task
    shared_task=SharedTask()
    namespace=dict(__name__='charge_lane',shared_task=shared_task)
    exec(compile(CHARGE_SOURCE,'charge_lane.py','exec'),namespace)
    print('Starting units 5,23,32,35 with 16 processes each on',worker,flush=True)
    with ThreadPoolExecutor(2) as executor:
        ci=executor.submit(run_resumed)
        charges=executor.submit(namespace['main'])
        ci.result()
        charges.result()
    task.flush(wait_for_uploads=True)
    task.mark_completed()


def build(c):
    parent=c.get_task(ORIGINAL)
    baseline=c.get_task('61540ba80df44cd0b06d9b667f3dae22')['script']['diff']
    pool=c.get_task(REFERENCE)
    source=pool['script']['diff']
    assert digest(source.encode())==json.loads((ROOT/'resumed-pool16-retry-62-80.json').read_bytes())['source_sha256']
    reviews=assignment(parent['script']['diff'],'REVIEWS')
    assert replace_once(baseline,assignment(baseline,'REVIEWS'),reviews)==parent['script']['diff']
    source=replace_once(source,assignment(source,'REVIEWS'),reviews)
    source=replace_once(source,' and unit in (62, 80)',' and unit == 35')
    pos=source.index('def run_resumed():')
    source=source[:pos]+replace_once(source[pos:],'    task=Task.init()','    task=shared_task')
    source=source[:pos]+replace_once(source[pos:],'    task.mark_completed()', '    return')
    source=replace_once(source,"if __name__=='__main__':\n    run_resumed()", 'A100_WORKERS='+repr(WORKERS)+'\nCHARGE_SOURCE='+repr(charge_lane())+'\n'+inspect.getsource(run_batch)+"\nif __name__=='__main__':run_batch()")
    compile(source,ENTRY,'exec')
    return parent,source


def registered_job(c):
    reg=json.loads(RECORD.read_bytes())
    job=c.get_task(reg['task'])
    parent,program=build(c)
    assert job['parent']==parent['id']==reg['parent']==ORIGINAL
    assert job['script']['diff']==program and digest(program.encode())==reg['source_sha256']
    assert reg['units']==[5,23,32,35] and reg['processes_per_unit']==16
    if job.get('last_worker'):
        assert job['last_worker'] in WORKERS
    return job,reg


def prepare():
    c=CoverageReader();parent,src=build(c);sha=digest(src.encode())
    job=register_derived_task(c,parent,'V2V A100 parallel 5 23 32 35 16 ranks with steps '+sha[:12],ENTRY,src)
    reg=dict(task=job['id'],source_sha256=sha,parent=ORIGINAL,units=[5,23,32,35],processes_per_unit=16,ci_template=REFERENCE)
    save_once(RECORD,encoded(reg));print(reg,flush=True)
    save_once(ROOT/f'resumed-activation-task-{sha[:12]}.json',
              encoded(dict(task=job['id'],source_sha256=sha,units=list(CHARGE_UNITS),mixed_a100=True)))

    if job['status']=='created':
        q,=[q for q in c._api('queues.get_all',{'page_size':200})['queues'] if q['name']=='GPU4-A100']
        print(c._api('tasks.enqueue',dict(task=job['id'],queue=q['id'])),flush=True)


if __name__=='__main__':prepare()
