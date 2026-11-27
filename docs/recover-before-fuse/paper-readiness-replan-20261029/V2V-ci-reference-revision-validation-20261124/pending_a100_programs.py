"""Build the four-case A100 programs from SHA-pinned scientific entry points."""
import ast
import base64
import gzip
import inspect
import json

from prepare_a100_5_23_32_35 import assignment
from prepare_a100_four_unit_batch import WORKERS
from prepare_control_census import ROOT,digest
from queue_pending_a100_quartets import record,registered,statement
from start_revised_structure_causal import replace_once as once


def historical(c):
    from prepare_historical_semantics import verified_inputs
    from prepare_logged_fresh62 import rank_files
    parent=registered(c,'historical-unit44-fresh-state-task.json')
    semantic=registered(c,'historical-unit44-semantic-task.json')['script']['diff']
    source=parent['script']['diff']
    units=(44,71,75,78)
    specs=[]
    for n in units:
        batch=record('historical-raw-batch-8d43853c0c697c.json' if n in (44,71) else 'historical-raw-placement-fc4eea2c92154eae9fd0a92edc46680e.json')
        row,prior,pin,review=verified_inputs(c,n,batch)
        assert pin['task']==prior
        specs.append(dict(unit=n,producer=row['producer'],archive=row['archive'],sequence=row['case']['sequence_id'],readback=pin,review=review))
    source=once(source,statement(source,'SPECS'),'SPECS='+repr(specs))
    old="    prior=Task.get_task(task_id='64e68ffb60704345af095d2f60b264fd');assert str(prior.status)=='completed'"
    source=once(source,old,'')
    mark="        n=spec['unit']"
    source=once(source,mark,mark+"\n        prior=Task.get_task(task_id=spec['readback']['task']);assert str(prior.status)=='completed'")
    node,=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.For) and ast.unparse(n.target)=='(name, text)']
    files=ast.literal_eval(node.iter.func.value)
    original=repr(files)
    rank_files(files)
    # Keep the per-unit 16-rank setting for this historical group.
    driver=files['historical_fresh_driver.py']
    assert driver.count('== 8')==2 and driver.count('workers=8')==1
    files['historical_fresh_driver.py']=driver.replace('== 8','== 16').replace('workers=8','workers=16')
    source=once(source,original,repr(files))
    sem_args=semantic[semantic.index('                    args=[str(v/'):semantic.index('                    rc=cpu4_stream(')]
    a=source.index("                for k in ('fresh_state',):")
    b=source.index('                    rc=cpu4_stream(',a)
    block=source[a:b]
    mark="                    args=[str(root/'historical_fresh_driver.py')"
    block=once(block,"('fresh_state',)","('structure','causal','conditional_action_search','fresh_state')")
    i=block.index(mark)
    block=block[:i]+"                    if k=='fresh_state':\n"+'    '+block[i:]+"                    else:\n"+''.join('    '+line for line in sem_args.splitlines(keepends=True))
    source=source[:a]+block+source[b:]
    # The qualified fresh checker sets BLAS to one thread per process. Keep the worker's
    # existing memory admission and verify unit-level parallelism at entry.
    a=source.index('    assert worker in ',source.index('def main():'))
    b=source.index("    os.environ['CUDA_VISIBLE_DEVICES']",a)
    source=source[:a]+f"    assert worker in {WORKERS!r} and not sys.flags.optimize\n    assert tuple(s['unit'] for s in SPECS)==PARALLEL_UNITS\n"+source[b:]
    return parent,'PARALLEL_UNITS='+repr(units)+'\n'+source


def mixed_run(task,root):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from threading import Lock
    import base64,gzip
    worker=Task.get_task(task_id=task.id).data.last_worker
    assert worker in A100_WORKERS and tuple(sorted((*DIRECT_UNITS,62,68)))==PARALLEL_UNITS
    assert SPECS[0]['unit']==62 and len(SPECS)==1
    upload_lock=Lock()
    class SharedTask:
        id=task.id
        def upload_artifact(self,*args,**kwargs):
            with upload_lock:
                return task.upload_artifact(*args,**kwargs)
        def flush(self,**kwargs):
            with upload_lock:
                return task.flush(**kwargs)
    shared=SharedTask()
    direct={'__name__':'direct_catalog_lane'}
    exec(compile(DIRECT_SOURCE,'registered_direct.py','exec'),direct)
    assert set(DIRECT_UNITS)==set(direct['UNITS'])
    direct_root=root/'direct'
    direct_root.mkdir()
    direct['extract_package'](direct_root)
    catalog_path=direct_root/'direct-ci-catalog.json'
    assert sha(catalog_path)==direct['CATALOG_SHA']
    catalog=json.loads(catalog_path.read_bytes())
    assert [60,69,26,8] in catalog['batches'] and set(DIRECT_UNITS)<={60,69,26,8}
    rows=[r for r in catalog['units'] if r['unit'] in DIRECT_UNITS]
    assert sorted(r['unit'] for r in rows)==list(DIRECT_UNITS)
    for name in direct['RUNTIME_NAMES']:
        src=direct_root/('original-persistent-forest.py' if name.endswith('/persistent_forest.py') else 'frozen-runtime/'+name)
        dst=direct_root/'original-runtime'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        os.link(src,dst)
    (direct_root/'pending_direct_rank_checks.py').write_text(RANK_SOURCE)
    assert sha(direct_root/'pending_direct_rank_checks.py')==RANK_SHA
    charge={'__name__':'component_charges'}
    exec(compile(CHARGE_PROGRAM,'registered_charge.py','exec'),charge)
    charge_root=root/'charge'
    charge_root.mkdir()
    for name,(pin,packed) in charge['FILES'].items():
        assert Path(name).name==name
        dest=charge_root/name
        dest.write_bytes(gzip.decompress(base64.b64decode(packed,validate=True)))
        assert sha(dest)==pin
    spec=json.loads((charge_root/'unit68.json').read_bytes())
    assert spec['case']['unit']==68 and charge['UNITS']==(68,)
    needed=sum(r['database']['bytes']+r['archive']['bytes'] for r in [*rows,spec])+FRESH_BYTES
    assert shutil.disk_usage(root).free>needed+128*1024**2
    guard=Lock()
    sample_sha=direct['verify_predecessor']()
    admission=direct['qualify'](shared,direct_root,rows,sample_sha,worker,guard)

    def run(n):
        print('V2V_UNIT_START',n,worker,flush=True)
        if n==62:
            fresh_root=root/'fresh'
            fresh_root.mkdir()
            run_semantics(shared,fresh_root)
        elif n==68:
            report=charge['run_unit'](n,charge_root)
            assert report['unit']==68 and report['database_sha256']==spec['database_sha256']
            dest=charge_root/'unit68-activation-charges.json'
            dest.write_text(json.dumps(dict(report,task=task.id,worker=worker),sort_keys=True)+'\n')
            assert shared.upload_artifact(dest.stem,dest,wait_on_upload=True)
        else:
            row,=[r for r in rows if r['unit']==n]
            direct['run_unit'](shared,direct_root,row,worker,sample_sha,admission,guard)
        print('V2V_UNIT_FINISH',n,worker,flush=True)
    errors={}
    with ThreadPoolExecutor(max_workers=len(PARALLEL_UNITS)) as pool:
        jobs={pool.submit(run,n):n for n in PARALLEL_UNITS}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                import traceback
                traceback.print_exc()
                errors[jobs[job]]=repr(exc)
    shared.flush(wait_for_uploads=True)
    if errors:
        raise RuntimeError(str(errors))


def mixed(c):
    from prepare_charge_quartet import build as quartet
    from prepare_resumed_activation_task import source as charge_source
    parent=registered(c,'historical-unit62-fresh-state-task.json')
    assert parent['status']=='stopped' and 'unit62-independent-fresh_state' not in [a['key'] for a in parent['execution'].get('artifacts',[])]
    r,=[j for j in record('direct-ci-batch-tasks.json')['jobs'] if j['units']==[60,69,26,8]]
    direct=c.get_task(r['task'])['script']['diff']
    assert digest(direct.encode())==r['source_sha256']
    direct=once(direct,statement(direct,'UNITS'),'UNITS=(8,26)')
    direct=once(direct,"run_checker(task,[root/'direct_ci_case.py','--catalog-sha256',CATALOG_SHA,'--unit',unit,'--database'",
                "run_checker(task,[root/'pending_direct_rank_checks.py','--catalog-sha256',CATALOG_SHA,'--unit',unit,'--database'")
    a=direct.index("    with log.open('xb') as out:")
    b=direct.index('    if status:',a)
    direct=direct[:a]+"""    with log.open('xb') as out:
        with subprocess.Popen([sys.executable,'-Bu',*map(str,args)],env=env,cwd=work,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as child:
            for line in child.stdout:
                out.write(line)
                if line.startswith(b'V2V_DIRECT_STEP'):
                    print(line.decode().rstrip(),flush=True)
            status=child.wait()
"""+direct[b:]
    src=quartet()
    extra=ast.literal_eval(ast.parse(assignment(charge_source((68,)),'FILES')).body[0].value)
    files=ast.literal_eval(ast.parse(assignment(src,'FILES')).body[0].value)
    files={name:blob for name,blob in files.items() if not (name.startswith('unit') and name.endswith('.json'))}
    files.update(extra)
    spec=json.loads(gzip.decompress(base64.b64decode(files['unit68.json'][1])))
    from prepare_charge_quartet import FORESTS
    assert {r['forest_sha256'] for r in spec['intervals']}<=FORESTS
    src=once(src,assignment(src,'FILES'),'FILES='+repr(files))
    src=once(src,assignment(src,'UNITS'),'UNITS=(68,)')
    # Only run_unit is used. The outer task owns both placement and publication.
    src=src[:src.index('def main():')]
    rank=(ROOT/'pending_direct_rank_checks.py').read_text()
    fresh=parent['script']['diff']
    cfg=record('resumed-activation-inputs/unit62.json')
    size=cfg['archive']['bytes']+cfg['database']['bytes']
    definitions=dict(PARALLEL_UNITS=(8,26,62,68),DIRECT_UNITS=(8,26),A100_WORKERS=WORKERS,FRESH_BYTES=size,
                     DIRECT_SOURCE=direct,RANK_SOURCE=rank,RANK_SHA=digest(rank.encode()),CHARGE_PROGRAM=src)
    code='\n'.join(k+'='+repr(v) for k,v in definitions.items())+'\n'
    fresh=once(fresh,'        run_semantics(task,root)','        mixed_run(task,root)')
    fresh=once(fresh,"if __name__=='__main__':main()",inspect.getsource(mixed_run)+"\nif __name__=='__main__':main()")
    return parent,code+fresh
