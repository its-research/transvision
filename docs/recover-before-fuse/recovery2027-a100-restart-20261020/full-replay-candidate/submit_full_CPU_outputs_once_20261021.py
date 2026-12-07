"""First full-output independent audit after registered input admission."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORKER='10.100.34.18-A100:gpu4,5,6,7'
QUEUE='9350f33af13a448da8339eb7bea52fdf'
NAME='full46 recovery2027 independent factors then semantics CPU 20261021'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    state_path=HERE/'full-CPU-output-submission-20261021.json'
    assert not state_path.exists(),'Inspect existing attempt; no automatic retry'
    terminal=json.loads((HERE/'CPU-input-preflight-transport-fixed-terminal-20261021.json').read_text())
    assert terminal['status']=='completed' and terminal['input_runtime_admission_passed']
    proof_path=Path(terminal['artifact']['path']);assert sha(proof_path)==terminal['artifact']['sha256']
    proof=json.loads(proof_path.read_text());runner=HERE/'run_streamed_CPU_entry.py'
    ready=json.loads((HERE/'full-CPU-entry-readiness-20261021.json').read_text())
    assert sha(runner)==ready['runner']['sha256']
    job_path=HERE/'full-streamed-CPU-job-20261021.json';assert sha(job_path)==ready['job']['sha256']
    envelope=json.loads(job_path.read_text());job=envelope['job']
    assert all(sha(p)==pin for p,pin in job['source_files'].items())
    spec=importlib.util.spec_from_file_location('full_entry',runner);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    observed_rss=module.require_admission(proof,job)
    plan=dict(runner_sha256=sha(runner),input_admission_task=terminal['task_id'],
        input_admission_artifact={k:terminal['artifact'][k] for k in ('bytes','sha256')},
        job_artifact=dict(bytes=job_path.stat().st_size,sha256=sha(job_path)),
        minimum_available_memory_bytes=observed_rss+envelope['preparation']['four_process_database_scratch_bytes'],
        free_filesystem_reserve_bytes=8*1024**3)
    from clearml import Task
    from clearml.backend_api.session import Session
    session=Session();admission=Task.get_task(task_id=terminal['task_id']);assert str(admission.status)=='completed'
    assert admission.artifacts['input-runtime-admission'].hash==terminal['artifact']['sha256']
    assert hashlib.sha256(admission.data.script.diff.encode()).hexdigest()==module.PREFLIGHT_SHA
    container=admission.data.to_dict()['container']
    def resources():
        response=session.send_request('workers','get_all',json={});response.raise_for_status();now=datetime.datetime.now(datetime.timezone.utc);seen=[]
        for row in response.json()['data']['workers']:
            if not row['id'].startswith('10.100.34.18-A100:gpu'):continue
            if not set(map(int,row['id'].split(':gpu')[1].split(','))) & {4,5,6,7}:continue
            assert not row.get('task'),'Physical intersection occupied'
            age=(now-datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds();assert 0<=age<90
            seen.append(dict(worker=row['id'],age_seconds=age))
        assert any(r['worker']==WORKER for r in seen)
        return dict(checked_at=now.isoformat(),overlapping_workers=seen)
    capacity=resources();assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='^'+NAME+'$')
    state=dict(task_id=None,status='clone_requested',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan=plan,expected_worker=WORKER,queue_id=QUEUE,capacity=capacity,scope='all46 sequences7445events225177factors then full restricted forest/state/action/output semantics',automatic_retry=False,scientific_acceptance=False)
    def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
    with state_path.open('x') as stream:json.dump(state,stream,indent=2)
    task=Task.clone(admission,name=NAME);state.update(task_id=task.id,status='created');save()
    script=admission.data.script.to_dict();script.update(repository='',entry_point=runner.name,working_dir='.',diff=runner.read_text())
    response=session.send_request('tasks','edit',json={'task':task.id,'script':script});response.raise_for_status();assert response.json()['meta']['result_code']==200
    task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True,separators=(',',':'))})
    task.set_tags(['CPU-only','full46-independent-output-audit','factors-before-semantics','preserve-teacher3407'])
    assert task.upload_artifact('full-output-job',artifact_object=job_path,wait_on_upload=True)
    task.reload();a=task.artifacts['full-output-job'];assert a.hash==plan['job_artifact']['sha256'] and a.size==plan['job_artifact']['bytes']
    assert task.data.script.diff==runner.read_text() and task.data.to_dict()['container']==container
    assert json.loads(task.get_parameters()['General/plan'])==plan
    state.update(capacity=resources(),status='enqueue_requested');save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(status=str(task.status),enqueued_at=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    print(json.dumps(dict(task_id=task.id,status=str(task.status),expected_worker=WORKER)))
if __name__=='__main__':main()
