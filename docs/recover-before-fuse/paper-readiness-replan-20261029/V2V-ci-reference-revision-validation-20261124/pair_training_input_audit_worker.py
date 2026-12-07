"""Read-only admission of native row supervision for pair-model preparation."""
import hashlib, io, json, os, tarfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from urllib.parse import urlsplit
import numpy as np
from clearml import Task, StorageManager

PARALLEL_UNITS = [1337, 2027, 3407]
CASES = [1337, 2027, 3407]
RECIPES = {}  # Injected frozen source receipts, never inferred labels.

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(seed):
    started=time.monotonic();spec=RECIPES[str(seed)]['input_bundle']
    art=Task.get_task(task_id=spec['task']).artifacts[spec['key']]
    assert art.hash==spec['sha256'] and art.size==spec['bytes']
    uri=urlsplit(art.url);assert uri.netloc in {'10.100.34.118:8081','10.100.35.118:8081'}
    print('PAIR_INPUT_STEP',seed,os.getpid(),'download',0,spec['bytes'],flush=True)
    path=Path(StorageManager.get_local_copy(remote_url=uri._replace(netloc='10.100.34.118:8081').geturl(),extract_archive=False))
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    assert h.hexdigest()==spec['sha256'] and path.stat().st_size==spec['bytes']
    counts=dict(nodes=0,known_cross_edges=0,positive_cross_edges=0,known_temporal_edges=0,positive_temporal_edges=0,unknown_cross_edges=0)
    with tarfile.open(path) as tar:
        names={m.name.removeprefix('./'):m for m in tar.getmembers() if m.isfile()}
        def read(name):return tar.extractfile(names[name]).read()
        plan=json.loads(read('bundle-plan.json'))
        assert sha(read('bundle-plan.json'))==RECIPES[str(seed)]['bundle_plan_sha256']
        manifest_bytes=read('rows/manifest.json');manifest=json.loads(manifest_bytes)
        for name,key in [('rows/manifest.json','manifest_sha256'),('row-admission.json','row_admission_sha256'),('partition.json','partition_sha256')]:
            assert sha(read(name))==plan['semantic'][key]
        assert plan['raw_YAML_or_GT_boxes_or_IDs_or_official_test_arrays_in_bundle'] is False
        records=manifest.get('shards',manifest.get('sequences'))
        assert isinstance(records,list)
        for index,record in enumerate(records):
            raw=read('rows/'+record['path']);assert sha(raw)==record['sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:a={k:z[k] for k in z.files}
            assert a['features'].shape==(record['nodes'],203)
            counts['nodes']+=record['nodes']
            for row,length in enumerate(a['lengths']):
                parents=a['contexts'][row,:int(length)-1]
                assert a['contexts'][row,int(length)-1]==row
                cross=a['source'][parents]!=a['source'][row]
                known=a['known'][row,1:int(length)];positive=a['positive'][row,1:int(length)]
                assert not np.any(positive & ~known)
                counts['known_cross_edges']+=int(np.sum(cross & known))
                counts['positive_cross_edges']+=int(np.sum(cross & positive))
                counts['unknown_cross_edges']+=int(np.sum(cross & ~known))
                counts['known_temporal_edges']+=int(np.sum(~cross & known))
                counts['positive_temporal_edges']+=int(np.sum(~cross & positive))
            print('PAIR_INPUT_STEP',seed,os.getpid(),'shards',index+1,len(records),'elapsed',round(time.monotonic()-started,2),flush=True)
    return dict(seed=seed,input=spec,counts=counts,manifest_sha256=sha(manifest_bytes),
                stage='row_supervision_inventory',pair_training_started=False,
                remaining_gate='Frame pair assignments and dustbin labels must be reconstructed and independently checked; forest birth is not pair dustbin.',
                elapsed_seconds=time.monotonic()-started)

if __name__=='__main__':
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Training',task_name='V2V pair input admission',auto_connect_frameworks=False)
    assert CASES==PARALLEL_UNITS and set(map(int,RECIPES))==set(CASES)
    results=[]
    with ProcessPoolExecutor(3) as pool:
        futures={pool.submit(run,seed):seed for seed in CASES}
        for f in as_completed(futures):
            result=f.result();results.append(result)
            task.upload_artifact('pair-input-'+str(result['seed']),result,wait_on_upload=True)
    task.upload_artifact('pair-input-admission',results,wait_on_upload=True)
    task.close()
