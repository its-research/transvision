"""Replay failed sequence histories with pinned inputs and preserve each diagnostic database."""
import hashlib
import json
import tarfile

from dispatch_native_geometry import ROOT, PARENT, PREAMBLE, idle_queue, package
from dispatch_native_m1_readback import worker_inputs
from prepare_control_census import ClearML, register_derived_task

FAILED = '3b9333d89d25427fb979df9cc8707632'
WORKER = '''
def validate(group, sequence, root):
    from run_native_geometry import prepare_case
    from run_native_geometry_parallel import initialize_sequence_worker, run_sequence
    initialize_sequence_worker()
    cache, events, config, binding, _, _ = prepare_case(group, root)
    selected = [row for row in events if row['sequence_id']==sequence]
    assert selected
    out = root/f'validation-{group}-{sequence}'
    try:
        run_sequence(cache.root, cache.manifest_sha256, sequence, selected, out, config, binding, False)
        status = 'complete'
    except Exception as exc:
        if not (out/'failure.json').is_file():
            raise
        print('VALIDATION_FAILURE',group,sequence,repr(exc),flush=True)
        status = 'failed'
    archive = root/(out.name+'.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        tar.add(out,arcname='output')
    return status,archive

if __name__=='__main__':
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='geometry repair validation',auto_connect_frameworks=False)
    with TemporaryDirectory(dir='/clearml_agent_cache') as temp:
        root=Path(temp)
        for record in INPUT.values():
            with tarfile.open(download(record)) as tar:
                tar.extractall(root,filter='data')
        for name,source in OVERRIDES.items():
            (root/name).write_text(source)
        tracker=root/'transvision/models/event_track_v2x/persistent_component_tracking.py'
        original=tracker.read_text()
        msg="raise ValueError('shared component prefix/frontier capacity exhausted; transaction not committed')"
        assert original.count(msg)==1
        tracker.write_text(original.replace(msg,"raise ValueError(f'prefix={prefix_count}/{self.config.max_total_prefix_nodes}, frontier={frontier_count}/{self.config.max_total_frontier}; transaction not committed')"))
        subprocess.run([sys.executable,'-m','pip','install','cryptography==46.0.3'],check=True)
        subprocess.run([sys.executable,'-c','import cryptography'],check=True)
        sys.path.insert(0,str(root))
        os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        failures=[]
        with ProcessPoolExecutor(sum(map(len,TARGETS.values()))) as pool:
            jobs={pool.submit(validate,g,s,root):(g,s) for g in CASES for s in TARGETS[g]}
            for future in as_completed(jobs):
                g,s=jobs[future]
                try:
                    status,archive=future.result()
                    assert task.upload_artifact(f'geometry-validation-{g}-{s}',archive,wait_on_upload=True)
                    if status!='complete':
                        failures.append((g,s))
                except Exception as exc:
                    failures.append((g,s))
                    print('VALIDATION_EXCEPTION',g,s,repr(exc),flush=True)
        if failures:
            raise RuntimeError(f'geometry sequences requiring repair: {failures}')
    task.close()
'''

def main():
    c=ClearML()
    old=c.get_task(FAILED)
    assert old['status']=='failed'
    hand=json.loads((ROOT/'geometry-seed1337-5090-handoff.json').read_bytes())
    processes=hand['post_handoff_readback']['steps']
    targets={g:[s for s,(pid,_) in processes[str(g)]['sequence_processes'].items()
                if pid in {288,297,296,301,287,290,282}] for g in range(3)}
    assert list(map(len,targets.values()))==[3,1,3]
    with tarfile.open(package(True,prefilter=True)) as tar:
        overlays={n:tar.extractfile(n).read().decode() for n in
                  ('transvision/models/event_track_v2x/persistent_forest.py','run_native_geometry_parallel.py')}
    src=PREAMBLE.replace('[1337, 2027, 3407]','[0, 1, 2]').replace('__INPUT__',repr(worker_inputs(old))).replace('__OVERRIDES__',repr(overlays))
    src+='\nTARGETS = '+repr(targets)+'\n'+WORKER
    compile(src,'geometry_validation.py','exec')
    name='V2V geometry frozen-budget sequence repair '+hashlib.sha256(src.encode()).hexdigest()[:12]
    job=register_derived_task(c,c.get_task(PARENT),name,'geometry_validation.py',src)
    if job['status']=='created':
        queue=idle_queue(c)
        if queue and queue['name']=='GPU4-5090':
            c._api('tasks.enqueue',{'task':job['id'],'queue':queue['id']})
    print(job['id'],c._api('tasks.get_by_id',{'task':job['id']})['task']['status'])

if __name__=='__main__':
    main()
