"""Three registered artifacts, full SHA, fixed task/worker/source and scope joins.

Failure bytes are preserved before failing the scientific acceptance gate.
No publication, enqueue, stop/restart, model, cleanup or retry calls.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,sys,tarfile
from urllib.parse import urlsplit
from validate_gc_worker_evidence import strict_json,validate_gc_evidence
HERE=Path(__file__).resolve().parent
WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
DEST='http://10.100.34.118:8081'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def validate_registered_join(summary,result,result_sha,package_sha,proof):
    assert summary['gc_worker_pipeline_control_qualified'] is True
    assert summary['gc_control_report_SHA256']==result_sha
    assert summary['gc_control_package_SHA256']==package_sha
    assert summary['independent_directory_scope']==proof
    for k in ['eight_card_runtime_qualified','native_model_execution_started','original192worker_model_qualified','memory_benefit_proven','OOM_fixed','full_training_admitted','independent_numeric_acceptance','teacher_modified']:assert summary[k] is False
    assert result['passed'] is True
    return dict(actual_Linux24worker_pipeline_qualified=True,original192worker_model_qualified=False,full_training_admitted=False,memory_benefit_proven=False,OOM_fixed=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task-id',required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    if sys.flags.optimize:raise RuntimeError('enabled assertions required')
    prep=strict_json((HERE/'held-gc-package-preparation.json').read_bytes());grant=strict_json((HERE/'specific-gc-control-authorization.json').read_bytes());attempt=strict_json((HERE/'gc-execution-once.json').read_bytes())
    assert grant['human_approved'] is True and grant['CPU_GC_worker_control_once'] is True and grant['publication_once'] is True
    assert grant['package_sha256']==prep['asset']['sha256'] and grant['package_bytes']==prep['asset']['bytes'] and grant['destination']==DEST
    assert attempt['task_id']==a.task_id and attempt['bootstrap_sha256']==prep['bootstrap']['sha256']
    out=a.output.absolute();assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(p.is_symlink() for p in [out,*out.parents]);out.mkdir(exist_ok=False)
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task=Task.get_task(task_id=a.task_id);task.reload();status=str(task.status)
    assert status in ['completed','failed','stopped'],'preserve live task; never infer exit from stale observation'
    assert task.data.last_worker==WORKER
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==prep['bootstrap']['sha256']
    params=task.get_parameters();assert params['General/gc_pipeline_once_authorized']=='yes' and params['General/gc_pipeline_publication_task']==attempt['publication_task']
    names={'qualification-result':'.json','memory-watch':'.jsonl','partial-or-complete-rank-reports':'.tar.gz'}
    pins=[]
    for name,suffix in names.items():
        if name not in task.artifacts:continue
        item=task.artifacts[name];u=urlsplit(item.url);assert u.scheme=='http' and u.hostname=='10.100.34.118' and u.port==8081
        target=out/(name+suffix);h=hashlib.sha256();size=0
        with requests.get(item.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
            response.raise_for_status();response.raw.decode_content=False
            with target.open('xb') as stream:
                for b in iter(lambda:response.raw.read(1024**2),b''):stream.write(b);h.update(b);size+=len(b)
        assert size==item.size and h.hexdigest()==item.hash and sha(target)==item.hash
        pins.append(dict(name=name,path=str(target),bytes=size,sha256=item.hash))
        (out/'registered-artifact-readback.json').write_text(json.dumps(dict(task_id=a.task_id,status=status,readback=pins,scientific_qualification=False),indent=2)+'\n')
    assert len(pins)==3,'missing registered evidence; partial bytes remain preserved'
    assert status=='completed','failed terminal preserved; no automatic retry or qualification'
    files={}
    with tarfile.open(out/'partial-or-complete-rank-reports.tar.gz') as archive:
        for m in archive:
            path=Path(m.name);assert not path.is_absolute() and '..' not in path.parts
            if m.isdir():continue
            assert m.isfile() and path.parts[0]=='gc-control-output'
            name=Path(*path.parts[1:]).as_posix();assert name not in files
            data=archive.extractfile(m).read();assert len(data)==m.size;files[name]=data
    result=strict_json(files['gc-worker-pipeline-result.json']);source_pins=strict_json((HERE/'gc-control-source-pins.json').read_bytes())
    proof=validate_gc_evidence(result,files,source_pins)
    summary=strict_json((out/'qualification-result.json').read_bytes())
    qualified=validate_registered_join(summary,result,hashlib.sha256(files['gc-worker-pipeline-result.json']).hexdigest(),prep['asset']['sha256'],proof)
    manifest=[]
    for name,data in sorted(files.items()):
        target=out/'gc-control-output'/name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(data)
        assert sha(target)==hashlib.sha256(data).hexdigest();manifest.append(dict(name=name,bytes=len(data),sha256=sha(target)))
    evidence=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=a.task_id,status=status,registered_artifacts=pins,files=manifest,complete825file_scope=proof,qualification=qualified,independent_reader_SHA256=sha(HERE/'validate_gc_worker_evidence.py'),collector_SHA256=sha(__file__),formal_same_resource_speedup_claimed=False,new_native_model_retry_authorized=False)
    (out/'complete-GC24worker-control-readback.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(qualified))
if __name__=='__main__':main()
