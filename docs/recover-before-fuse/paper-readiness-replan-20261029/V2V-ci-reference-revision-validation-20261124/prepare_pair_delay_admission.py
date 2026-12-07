import base64,gzip,json
from pathlib import Path
from collect_native_clearml import CoverageReader
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[3]
def main():
    composition=REPO/'docs/recover-before-fuse/v2v-full-replay-inputs-20261011/bound-run-composition-20261021/composed-runs.json'
    runs=[r for r in json.loads(composition.read_text())['runs'] if r['split']=='official_test']
    data=[]
    cache_metadata={}
    for r in runs:
        mpath=Path(r['cache_manifest']['path']);m=json.loads(mpath.read_text());metadata=[]
        for entry in (m['frames'] if str(mpath) not in cache_metadata else []):
            p=mpath.parent/entry['metadata']['path']
            metadata.append(dict(entry=entry,raw=p.read_text(),arrays_present=(mpath.parent/entry['arrays']['path']).exists()))
        if metadata:cache_metadata[str(mpath)]=metadata
        metadata=cache_metadata[str(mpath)]
        schedule=Path(r['schedule']['path'].replace('/Users/lbin/transvision',str(REPO)))
        checkpoint=Path(r['checkpoint']['path'].replace('/Users/lbin/transvision',str(REPO)))
        data.append(dict(seed=r['seed'],delay=r['nominal_binding']['schedule']['remote_delay_us'],
                         manifest=mpath.read_text(),manifest_sha=r['cache_manifest']['sha256'],
                         schedule=schedule.read_text(),schedule_sha=r['schedule']['sha256'],
                         checkpoint=json.loads(checkpoint.read_text()),metadata=metadata))
    encoded=base64.b64encode(gzip.compress(json.dumps(data).encode())).decode()
    import subprocess
    from package_native_recovery import OUT
    payload=OUT/'pair-admission-inputs.gz'
    payload.write_bytes(gzip.compress(json.dumps(data).encode()))
    uploader="""from clearml import Task
from pathlib import Path
import json
p=Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
t=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V pair delay admission source metadata',task_type=Task.TaskTypes.data_processing,output_uri=True,reuse_last_task_id=False,auto_connect_frameworks=False)
assert t.upload_artifact('input',p/'pair-admission-inputs.gz',wait_on_upload=True)
t.close()
(p/'pair-admission-upload.json').write_text(json.dumps({'task':t.id}))
"""
    subprocess.run([str(OUT/'clearml-client/bin/python'),'-c',uploader],check=True)
    upload=json.loads((OUT/'pair-admission-upload.json').read_text())['task']
    program="""import base64,gzip,hashlib,json,os,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from clearml import Task
CASES=[0,1,2,3,4,5,6,7,8]
PARALLEL_UNITS=CASES
def input_data():
    from clearml import StorageManager
    from urllib.parse import urlsplit
    art=Task.get_task(task_id=__UPLOAD__).artifacts['input']
    u=urlsplit(art.url)._replace(netloc='10.100.34.118:8081').geturl()
    p=Path(StorageManager.get_local_copy(remote_url=u,extract_archive=False))
    return json.loads(gzip.decompress(p.read_bytes()))
DATA=None
def run(i):
    r=DATA[i];sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
    assert sha(r['manifest'])==r['manifest_sha'] and sha(r['schedule'])==r['schedule_sha']
    m=json.loads(r['manifest']);keys={};cal=set()
    for item in r['metadata']:
        assert sha(item['raw'])==item['entry']['metadata']['sha256']
        meta=json.loads(item['raw']);assert item['arrays_present']
        key=(meta['sequence_id'],meta['side'],meta['frame_id'])
        assert key not in keys;keys[key]=(meta,item['entry']['frame_sha256'])
        cal.add(meta['calibration_sha256'])
    counts=dict(events=0,exact_pair=0,single_source=0,multiple_source_frames=0,late_deliveries=0)
    for line in r['schedule'].splitlines():
        e=json.loads(line);ds=e['deliveries'];counts['events']+=1
        assert e['decision_us']==e['reference_us']+100000
        sides={d['side'] for d in ds}
        if len(ds)==2 and len(sides)==2:counts['exact_pair']+=1
        elif len(ds)==1:counts['single_source']+=1
        else:counts['multiple_source_frames']+=1
        for d in ds:
            meta,h=keys[(d['sequence_id'],d['side'],d['frame_id'])]
            assert h==d['frame_sha256']
            if d['arrival_us']>e['decision_us']:counts['late_deliveries']+=1
    assert len(cal)==1
    out=dict(seed=r['seed'],delay_us=r['delay'],counts=counts,cache_metadata_bound=True,
             calibration_sha256=list(cal)[0],checkpoint_kind=r['checkpoint']['kind'],
             pair_checkpoint_ready=r['checkpoint']['kind']=='rbf_pair_checkpoint_v1',
             direct_clean_link_ready=counts['exact_pair']==counts['events'] and not counts['late_deliveries'],
             full_array_sha_verified=False)
    print('DELAY_GATE_STEP',i,os.getpid(),out,flush=True)
    return out
if __name__=='__main__':
    assert CASES==PARALLEL_UNITS
    DATA=input_data()
    t=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V pair delay admission',auto_connect_frameworks=False)
    with ProcessPoolExecutor(4) as pool:r=list(pool.map(run,CASES))
    p=Path(tempfile.mkdtemp())/'pair-delay-admission.json';p.write_text(json.dumps(r,indent=2))
    assert t.upload_artifact('pair-delay-admission',p,wait_on_upload=True)
    t.close()
""".replace('__UPLOAD__',repr(upload))
    c=CoverageReader();p=c.get_task('0e003b1f3fd74d899d838884193dd34a')
    t=register_derived_task(c,p,'V2V nine pair baseline cache calibration and delay admission four processes','pair_delay_admission.py',program);require_batch(t)
    q,=c._api('queues.get_all',{'name':'^GPU4-5090$'})['queues']
    if t['status']=='created':c._api('tasks.enqueue',{'task':t['id'],'queue':q['id']})
    (ROOT/'pair-delay-dispatch.json').write_text(json.dumps({'task':t['id']}))
    print(t['id'])
if __name__=='__main__':main()
