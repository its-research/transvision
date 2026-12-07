import base64,json,time
from pathlib import Path
from collect_native_clearml import OUT,CoverageReader,metadata_for
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch
ROOT=Path(__file__).resolve().parent

def main():
    while not (OUT/'trackeval-upload.json').exists():time.sleep(15)
    c=CoverageReader();upload=json.loads((OUT/'trackeval-upload.json').read_text())
    a=metadata_for(c.get_task(upload['task']),'trackeval-inputs')
    p=c.get_task('d6c93b6f6e8b429aaed97db6c44eefc4')
    jobs=[]
    for groups in ([0,1,2,3],[4,5,6,7,8]):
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
    root=Path(os.environ['TRACK_ROOT'])
    subprocess.run([sys.executable,str(root/'evaluate.py'),str(g),str(root)],check=True)
    return json.loads((root/f'trackeval-{g}.json').read_text())
if __name__=='__main__':
    assert CASES==PARALLEL_UNITS
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V auxiliary TrackEval',auto_connect_frameworks=False)
    root=Path(tempfile.mkdtemp(prefix='v2v-trackeval-'))
    art=Task.get_task(task_id=INPUT).artifacts['trackeval-inputs']
    uri=urlsplit(art.url)
    assert uri.netloc in {'10.100.34.118:8081','10.100.35.118:8081'}
    packed=Path(StorageManager.get_local_copy(remote_url=uri._replace(netloc='10.100.34.118:8081').geturl(),extract_archive=False))
    h=hashlib.sha256()
    with packed.open('rb') as fp:
        for block in iter(lambda:fp.read(4<<20),b''):h.update(block)
    assert h.hexdigest()==EXPECTED
    with tarfile.open(packed) as tar:tar.extractall(root,filter='data')
    deps=root/'deps'
    subprocess.run([sys.executable,'-m','pip','install','--target',str(deps),'numpy==1.26.4','scipy==1.13.1','shapely==2.0.7'],check=True)
    sys.path[:0]=[str(deps),str(root)]
    os.environ['TRACK_ROOT']=str(root)
    (root/'control.py').write_bytes(base64.b64decode(CONTROL))
    os.environ['PYTHONPATH']=str(deps)+os.pathsep+str(root)
    code="import json; from pathlib import Path; from control import validate; print(json.dumps(validate(Path("+repr(str(root))+"))))"
    control=json.loads(subprocess.check_output([sys.executable,'-c',code],text=True))
    print('ADAPTER_CONTROLS_PASSED',control,flush=True)
    proof=root/'adapter-validation.json';proof.write_text(json.dumps(control))
    assert task.upload_artifact('adapter-validation',proof,wait_on_upload=True)
    with ProcessPoolExecutor(4) as pool:
        futures={pool.submit(run,g):g for g in CASES}
        from concurrent.futures import as_completed
        for f in as_completed(futures):
            r=f.result();g=r['group']
            assert task.upload_artifact(f'trackeval-{g}',root/f'trackeval-{g}.json',wait_on_upload=True)
            print('COHORT_COMPLETE',g,r['seconds'],r['metrics'],flush=True)
    task.close()
"""
        for k,v in {'__CASES__':repr(groups),'__INPUT__':repr(upload['task']),'__SHA__':repr(a['hash']),'__CONTROL__':repr(base64.b64encode((ROOT/'validate_trackeval_adapter.py').read_bytes()).decode())}.items():program=program.replace(k,v)
        t=register_derived_task(c,p,'V2V auxiliary BEV TrackEval four processes groups '+' '.join(map(str,groups)),'auxiliary_trackeval.py',program);require_batch(t)
        q,=c._api('queues.get_all',{'name':'^GPU4-5090$'})['queues']
        if t['status']=='created':c._api('tasks.enqueue',{'task':t['id'],'queue':q['id']})
        jobs.append(dict(task=t['id'],groups=groups))
        print(jobs[-1],flush=True)
    (ROOT/'trackeval-nine-dispatch.json').write_text(json.dumps(jobs,indent=2))
if __name__=='__main__':main()
