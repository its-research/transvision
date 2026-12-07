"""Prepared CPU file-preservation Task, not a software-matrix or model retry."""
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import subprocess

SOURCE='f9ced78dbacc411e8c8533effdb52f41'
SOURCE_ENTRY='560647548fc63826ff4cb803a0aa80ccfc6a755dccdb2480559cf001b39a20f8'
FILES='http://10.100.34.118:8081'
SOURCE_ROOT=Path('/clearml_agent_cache')/('rbf-fourcard-components-'+SOURCE)
ALLOWED={'components.stdout','components.stderr','component-results/counts.json',
         'component-results/state.json','component-results/logical-loader-wiring-controls.json',
         'component-results/runtime-components-result.json'}
for phase in ('logical_counts','logical_state','loader_wiring'):
    ALLOWED.update({'component-results/'+phase+'.stdout','component-results/'+phase+'.stderr'})


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read_small(root,name):
    part=PurePosixPath(name)
    need(not part.is_absolute() and '..' not in part.parts and str(part)==name,'safe owned relative report')
    path=root/name
    need(path.is_file() and not any(p.is_symlink() for p in (path,*path.parents)),'ordinary owned report')
    a=path.stat();need(0<=a.st_size<=16*1024**2,'bounded small report')
    b=path.read_bytes();z=path.stat()
    need((a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)==(z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns),'report changed')
    return b,dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def main():
    from clearml import Task
    task=Task.init();params=task.get_parameters()
    need(params.get('General/preserve_failed_software_reports_once_authorized')=='yes','specific preservation approval required')
    worker=os.environ.get('CLEARML_WORKER_ID')
    bindings=json.loads(params['General/candidate_bindings_json'])
    need(worker in bindings and worker.startswith('ubuntu26-2:gpu'),'approved host/four-card worker')
    expected=bindings[worker]['GPU_UUIDs'];need(len(set(expected))==len(expected)==4,'four physical UUIDs')
    observed=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    need(set(x.strip() for x in observed)==set(expected),'actual allocation UUID binding')
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    need(not set(x.strip() for x in busy).intersection(expected),'no physical overlap with active GPU computation')
    parent=Task.get_task(task_id=SOURCE);parent.reload()
    need(str(parent.status)=='failed' and parent.data.last_worker=='ubuntu26-2:gpu4,5,6,7','exact terminal source task')
    need(hashlib.sha256(parent.data.script.diff.encode()).hexdigest()==SOURCE_ENTRY,'original failed Task source')
    need(not parent.artifacts,'do not replace an already registered source collection')
    raw,spec=read_small(SOURCE_ROOT,'software-runtime-result.json');report=json.loads(raw)
    need(report['task_id']==SOURCE and report['worker']=='ubuntu26-2:gpu4,5,6,7','owned result identity')
    names=report['registered_small_files'];need(set(names)<=ALLOWED and len(names)<=12,'only original declared report outputs')
    records={'software-runtime-result.json':spec};total=len(raw)
    for name,declared in names.items():
        _,actual=read_small(SOURCE_ROOT,name);need(actual==declared,'full original declared SHA')
        total+=actual['bytes'];need(total<=64*1024**2,'bounded complete preservation')
        records[name]=actual
    out=SOURCE_ROOT.parent/('rbf-software-failure-preservation-'+task.id);out.mkdir()
    result=dict(task_id=task.id,source_task=SOURCE,source_task_status='failed',source_entry_sha256=SOURCE_ENTRY,
                started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),original_report_passed=report['passed'],
                original_report_error_type=report.get('error_type'),original_report_error=report.get('error'),
                preserved_files=records,preserved_bytes=total,model_or_dataset_executed=False,
                software_matrix_reexecuted=False,source_modified=False,actual_four_GPU_model_qualified=False,
                scientific_acceptance=False,automatic_retry=False)
    inspect.signature(task.upload_artifact).bind('test',artifact_object='synthetic',wait_on_upload=True,delete_after_upload=False,retries=0)
    task.output_uri=FILES
    for name,expected_spec in sorted(records.items()):
        _,actual=read_small(SOURCE_ROOT,name);need(actual==expected_spec,'source remains stable before upload')
        need(task.upload_artifact('preserved/'+name,artifact_object=str(SOURCE_ROOT/name),wait_on_upload=True,delete_after_upload=False,retries=0) is True,'report upload result')
    _,after=read_small(SOURCE_ROOT,'software-runtime-result.json');need(after==spec,'original source result remains unchanged')
    receipt=out/'preserved-source-binding.json';receipt.write_text(json.dumps(result,indent=2)+'\n')
    need(task.upload_artifact('preserved-source-binding.json',artifact_object=str(receipt),wait_on_upload=True,delete_after_upload=False,retries=0) is True,'preservation receipt upload')
    print(json.dumps(result),flush=True)
    task.mark_completed();task.close()


if __name__=='__main__':
    main()
