import base64,json,time
from pathlib import Path
from collect_native_clearml import OUT,CoverageReader,metadata_for
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch
ROOT=Path(__file__).resolve().parent

def main():
    while not (OUT/'m1-upload.json').exists():time.sleep(15)
    c=CoverageReader();upload=json.loads((OUT/'m1-upload.json').read_text())
    a=metadata_for(c.get_task(upload['task']),'m1-inputs')
    p=c.get_task('d6c93b6f6e8b429aaed97db6c44eefc4')
    jobs=[]
    registry = ROOT / 'm1-nine-dispatch.json'
    prior = json.loads(registry.read_text()) if registry.exists() else []
    preserved = []
    cohorts = set(range(9))
    for job in prior:
        task = c._api('tasks.get_by_id', {'task': job['task']})['task']
        keys = {a['key'] for a in task.get('execution', {}).get('artifacts', [])}
        keep = [g for g in job['groups'] if task['status'] in ('queued', 'in_progress') or f'm1-{g}' in keys]
        if keep:
            preserved.append(dict(task=job['task'], groups=keep))
            cohorts.difference_update(keep)
    groups_to_run = sorted(cohorts)
    batches = [groups_to_run] if len(groups_to_run) <= 5 else [groups_to_run[:4], groups_to_run[4:]]
    for groups in batches:
        if len(groups) < 2:
            continue
        program="""import base64,hashlib,importlib.util,json,os,subprocess,sys,tarfile,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from clearml import Task,StorageManager
from urllib.parse import urlsplit
CASES=__CASES__
PARALLEL_UNITS=__CASES__
INPUT=__INPUT__
EXPECTED=__SHA__
CONTROL=__CONTROL__
def run(g):
    root=Path(os.environ['TRACK_ROOT']);print(f'M1_PROCESS_START {g} {os.getpid()}',flush=True)
    subprocess.run([sys.executable,str(root/'run_native_m1.py'),str(g),str(root)],check=True)
    return dict(group=g)
if __name__=='__main__':
    assert CASES==PARALLEL_UNITS
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V auxiliary TrackEval',auto_connect_frameworks=False)
    root=Path(tempfile.mkdtemp(prefix='v2v-trackeval-'))
    art=Task.get_task(task_id=INPUT).artifacts['m1-inputs']
    uri=urlsplit(art.url)
    assert uri.netloc in {'10.100.34.118:8081','10.100.35.118:8081'}
    packed=Path(StorageManager.get_local_copy(remote_url=uri._replace(netloc='10.100.34.118:8081').geturl(),extract_archive=False))
    h=hashlib.sha256()
    with packed.open('rb') as fp:
        for block in iter(lambda:fp.read(4<<20),b''):h.update(block)
    assert h.hexdigest()==EXPECTED
    with tarfile.open(packed) as tar:tar.extractall(root,filter='data')
    os.environ['TRACK_ROOT']=str(root)
    os.environ['PYTHONPATH']=str(root)
    sys.path.insert(0,str(root))
    overrides=json.loads(base64.b64decode(CONTROL))
    for name,content in overrides.items():
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
    subprocess.run([sys.executable,'-m','pip','install','pytest','cryptography'],check=True)
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    subprocess.run([sys.executable,'-m','pytest','-q',str(root/'tests/event_track_v2x/test_native_m1_missing_source.py'),str(root/'tests/event_track_v2x/test_paper_pair_baselines.py')],check=True,cwd=root)
    print('M1_INDEPENDENT_CONTROLS_PASSED',flush=True)
    failed = []
    with ProcessPoolExecutor(4) as pool:
        futures={pool.submit(run,g):g for g in CASES}
        from concurrent.futures import as_completed
        for f in as_completed(futures):
            g = futures[f]
            try:
                f.result()
            except Exception as error:
                failed.append(g)
                print('M1_COHORT_FAILED', g, repr(error), flush=True)
                continue
            archive=root/f'm1-{g}.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:tar.add(root/f'output-{g}',arcname='output')
            assert task.upload_artifact(f'm1-{g}',archive,wait_on_upload=True)
            print('M1_COHORT_COMPLETE',g,flush=True)
    if failed:
        raise RuntimeError(f'M1 failed cohorts: {failed}')
    task.close()
"""
        for k,v in {'__CASES__':repr(groups),'__INPUT__':repr(upload['task']),'__SHA__':repr(a['hash']),'__CONTROL__':repr(base64.b64encode(json.dumps({
'run_native_m1.py':(ROOT/'run_native_m1.py').read_text(),
 'transvision/models/event_track_v2x/tracking_v2.py':(ROOT.parents[3]/'transvision/models/event_track_v2x/tracking_v2.py').read_text(),
 'transvision/models/event_track_v2x/prediction_features.py':(ROOT.parents[3]/'transvision/models/event_track_v2x/prediction_features.py').read_text(),
 'transvision/models/event_track_v2x/paper_pair_baselines.py':(ROOT.parents[3]/'transvision/models/event_track_v2x/paper_pair_baselines.py').read_text(),
 'tools/event_track_v2x/run_paper_pair_baselines.py':(ROOT.parents[3]/'tools/event_track_v2x/run_paper_pair_baselines.py').read_text(),
'tests/event_track_v2x/test_native_m1_missing_source.py':(ROOT.parents[3]/'tests/event_track_v2x/test_native_m1_missing_source.py').read_text()
}).encode()).decode())}.items():program=program.replace(k,v)
        t=register_derived_task(c,p,'V2V native M1 cross platform score readback replay four processes groups '+' '.join(map(str,groups)),'native_m1_worker.py',program);require_batch(t)
        q,=c._api('queues.get_all',{'name':'^GPU4-5090$'})['queues']
        if t['status']=='created':c._api('tasks.enqueue',{'task':t['id'],'queue':q['id']})
        jobs.append(dict(task=t['id'],groups=groups))
        print(jobs[-1],flush=True)
    registry.write_text(json.dumps(preserved+jobs,indent=2))
if __name__=='__main__':main()
