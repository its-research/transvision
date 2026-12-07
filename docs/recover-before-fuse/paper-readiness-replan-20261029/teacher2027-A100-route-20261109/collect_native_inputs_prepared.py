"""Complete small-report readback, including failed attempts; no re-execution."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008'
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
os.environ['CLEARML_CACHE_DIR']=str(ROOT/'collector-cache')


def main():
    from clearml import Task
    record=json.loads((ROOT/'dispatch-attempt.json').read_text())
    t=Task.get_task(task_id=record['task_id']);t.reload()
    assert str(t.status) in ('completed','failed','stopped')
    assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==record['entry_sha256']
    a=t.artifacts['native-input-admission'];before=(a.url,a.size,a.hash)
    assert a.url.startswith('http://10.100.34.118:8081/') and 0<a.size<1048576
    with (ROOT/'collection-attempt.json').open('x') as f:json.dump({'task_id':t.id,'automatic_retry':False},f)
    path=a.get_local_copy(extract_archive=False);assert path
    raw=Path(path).read_bytes()
    assert len(raw)==a.size and hashlib.sha256(raw).hexdigest()==a.hash
    report=json.loads(raw);assert report['task_id']==t.id
    assert report['production_started'] is False and report['model_forward_executed'] is False
    t.reload();a=t.artifacts['native-input-admission'];assert (a.url,a.size,a.hash)==before
    with (ROOT/'native-input-admission-readback.json').open('xb') as f:f.write(raw)
    accepted=(str(t.status)=='completed' and report.get('all_twelve_assets_SHA_passed') is True
        and report.get('native_path_write_readback_passed') is True
        and report.get('empirical_capacity_threshold_passed') is True)
    proof=dict(task_id=t.id,status=str(t.status),report_bytes=len(raw),report_sha256=a.hash,
               full_SHA_readback=True,native_and_input_stage_passed=accepted,
               full_production_capacity_proven=False,production_started=False)
    with (ROOT/'collection-proof.json').open('x') as f:json.dump(proof,f,indent=2)
    print(json.dumps(proof))


if __name__=='__main__':main()
