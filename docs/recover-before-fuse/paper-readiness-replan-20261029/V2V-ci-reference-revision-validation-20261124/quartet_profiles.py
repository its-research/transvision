"""Profile both kernels concurrently across four real archives in a ClearML worker."""
import argparse
import inspect
import json

from prepare_control_census import ROOT, ClearML, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from queue_pending_a100_quartets import RECORDS, registered
from start_revised_structure_causal import replace_once as once

UNITS=(44,71,75,78)
PROFILE=RECORDS/'historical-packed-profile.json'
HOSTS={'GPU4-2080ti':'ubuntu26-2','GPU4-5090':'10.100.34.130-5090','GPU4-3090':'10.100.34.27-3090'}


def profile_runtime(task,root):
    from concurrent.futures import ThreadPoolExecutor
    import resource
    import threading
    for key,body in PROFILE_SOURCES.items():
        (root/key).write_text(body)
    result={}
    lock=threading.Lock()
    def control(spec):
        n=spec['unit']
        d=root/f'control-{n}'
        d.mkdir()
        receipt=d/'readback.json'
        download_registered(spec['readback'],receipt)
        read=json.loads(receipt.read_bytes())
        assert read['unit']==n and read['all_event_ids_and_serialized_outputs_verified'] is True
        assert read['archive']==spec['archive'] and read['producer']==spec['producer']
        compressed=d/'archive.tar.gz'
        download_registered(dict(spec['archive'],task=spec['producer']),compressed)
        db=d/'sequence.sqlite'
        with tarfile.open(compressed,'r|gz') as archive:
            p=read['database']
            for m in archive:
                if m.name==p['member']:
                    assert m.isfile() and m.size==p['bytes'] and not db.exists()
                    with archive.extractfile(m) as inp,db.open('xb') as out:shutil.copyfileobj(inp,out,2**20)
        assert sha(db)==p['sha256']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        results={}
        for mode in (('baseline','optimized') if n in (44,75) else ('optimized','baseline')):
            out=d/(mode+'.json')
            print('QUARTET_CONTROL',n,mode,'started',flush=True)
            subprocess.run([sys.executable,'-Bu',str(root/'quartet_kernel_control.py'),mode,str(db),str(out)],env=env,check=True)
            results[mode]=json.loads(out.read_bytes())
        assert results['baseline']['result']==results['optimized']['result'] and sha(db)==p['sha256']
        with lock:
            result[n]=dict(database_sha256=p['sha256'],readback=spec['readback'],**results)
            print('QUARTET_CONTROL',n,json.dumps(result[n]),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(control,SPECS))
    assert sorted(result)==list(PARALLEL_UNITS)
    path=root/'quartet-profile.json'
    path.write_text(json.dumps(dict(task=task.id,worker=os.environ['CLEARML_WORKER_ID'],units=result,
                    source_pins={k:sha(root/k) for k in PROFILE_SOURCES},production_acceptance=False,
                    cache_free_bytes=shutil.disk_usage(root).free),sort_keys=True))
    assert task.upload_artifact('quartet-profile',path,wait_on_upload=True)


def kernel_source():
    cursor = (ROOT/'quartet_prefix_kernel.py').read_text()
    cursor = once(cursor, 'self.rows = Observations(db,', 'self.rows = PackedObservations(db,')
    assert cursor.count('self.rows.meta[i][1]') == 2
    cursor = cursor.replace('self.rows.meta[i][1]', 'self.rows.slots[i]')
    # Only materialize the selected implementation in the executable.
    cursor = cursor[:cursor.index('class Observations:')] + cursor[cursor.index('def install('):]
    return cursor + '\n' + (ROOT/'quartet_packed_observations.py').read_text()


def build_profile(parent, packed=True):
    from build_revised_fresh import sources
    s=parent['script']['diff']
    guard="    assert worker in ('10.100.34.18-A100:gpu0,1,2,3', '10.100.34.18-A100:gpu4,5,6,7') and not sys.flags.optimize"
    ids=tuple(h+':'+g for h in HOSTS.values() for g in ('gpu0,1,2,3','gpu4,5,6,7'))
    s=once(s,guard,f'    assert worker in {ids!r} and not sys.flags.optimize')
    s=once(s,"    assert shutil.disk_usage(native).free>454501766510+10*1024**3","    print('PROFILE_RESOURCES',shutil.disk_usage(native).free,len(os.sched_getaffinity(0)),flush=True)\n    assert shutil.disk_usage(native).free>454501766510+10*1024**3")
    code={k:(ROOT/k).read_text() for k in ('quartet_kernel_control.py','quartet_prefix_kernel.py')}
    if packed:
        code['quartet_prefix_kernel.py']=kernel_source()
    code['revised_oracle.py']=sources()['revised_oracle.py']
    s=once(s,'        run_semantics(task,root)','        profile_runtime(task,root)')
    return once(s,'\ndef main():','\nPROFILE_SOURCES='+repr(code)+'\n'+inspect.getsource(profile_runtime)+'\ndef main():')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indexed',action='store_true',help='Reproduce the initial bounded JSON-cache comparison')
    options=parser.parse_args()
    c=ClearML()
    parent=registered(c,'a100-pending-quartets-20261127/historical.json')
    source=build_profile(parent,packed=not options.indexed)
    compile(source,'quartet_profile.py','exec')
    pin=digest(source.encode())
    t=register_derived_task(c,parent,'V2V 44 71 75 78 bounded kernel comparison '+pin[:12],'quartet_profile.py',source)
    registry=RECORDS/'historical-profile.json' if options.indexed else PROFILE
    save_once(registry,encoded(dict(task=t['id'],parent=parent['id'],source_sha256=pin,units=UNITS)))
    queue=enqueue_on_idle_four(c,t['id'],pool_hosts=HOSTS)
    print(t['id'],queue,c._api('tasks.get_by_id',dict(task=t['id']))['task']['status'],flush=True)


if __name__=='__main__':
    main()
