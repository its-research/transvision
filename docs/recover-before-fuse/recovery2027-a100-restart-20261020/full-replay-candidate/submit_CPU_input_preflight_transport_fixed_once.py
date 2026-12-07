"""Submit the full-input CPU admission on the free A100 four-card worker.

No numerical replay-output verification and no automatic retry. The live
teacher retains its binding, all artifacts and its free-space admission reserve.
"""
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
INPUTS=Path('/Volumes/Data/test/recover-before-fuse/full46-CPU-inputs-20261021')
WORKER='10.100.34.18-A100:gpu4,5,6,7'
QUEUE='9350f33af13a448da8339eb7bea52fdf'
NAME='full46 recovery2027 A100 CPU input admission identity transfer 20261021'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    approval=json.loads((HERE/'CPU-input-preflight-retry-authority-20261021.json').read_text())
    assert approval['approved_once'] is True and approval['previous_failed_task']=='a0dfca28f231495393494f99ce94fe8a'
    assert approval['source_sha256']==sha(HERE/'preflight_CPU_runtime.py')
    state_path=HERE/'CPU-input-preflight-transport-fixed-submission-20261021.json'
    assert not state_path.exists(),'Existing attempt must be inspected; never retry automatically'
    source=(HERE/'preflight_CPU_runtime.py').read_text()
    controls=json.loads((HERE/'CPU-runtime-source-restore-v3-controls.json').read_text())
    assert controls['passed'] and controls['preflight_sha256']==hashlib.sha256(source.encode()).hexdigest()
    package=HERE/'cpu-reader-source-package-v3-20261021'
    manifest=json.loads((package/'manifest.json').read_text())
    assert sha(package/'sources.tar.gz')==manifest['archive_sha256']
    assert all(sha(r['original_path'])==r['sha256'] for r in manifest['files'])
    files={'source-archive':package/'sources.tar.gz','source-manifest':package/'manifest.json',
           'input-preparation':INPUTS/'preparation.json','input-members':INPUTS/'input-members.json',
           'input-sidecars':INPUTS/'input-sidecars.tar.gz'}
    preparation=json.loads(files['input-preparation'].read_text())
    assert sha(files['input-members'])==preparation['input_manifest_sha256']
    assert sha(files['input-sidecars'])==preparation['sidecar_archive_sha256']
    submitted=json.loads((HERE/'full-submission.json').read_text())['plan']
    assert preparation['raw_cache_artifact']==submitted['cache_archive']
    local=json.loads((HERE/'local-cache-admission-current-plan.json').read_text())
    assets={k:dict(sha256=sha(v),bytes=v.stat().st_size) for k,v in files.items()}
    plan=dict(assets=assets,cache_archive=submitted['cache_archive'],
              source_bytes=manifest['bytes'],restored_input_bytes=preparation['raw_cache_restored_bytes']+preparation['sidecar_raw_bytes'],
              metadata_bytes=sum(r['bytes'] for r in assets.values()),
              expected_GPU_UUIDs=submitted['threaded_optimization']['expected_GPU_UUIDs'],
              expected_binding=local['binding'],checkpoint_path=local['checkpoint'],
              scope='Full original input and four-process source/runtime admission only; no output numerical or semantic checks',
              source_sha256=hashlib.sha256(source.encode()).hexdigest(),scientific_acceptance=False)
    from clearml import Task
    from clearml.backend_api.session import Session
    session=Session()
    previous=Task.get_task(task_id=approval['previous_failed_task'])
    assert str(previous.status)=='failed'
    assert hashlib.sha256(previous.data.script.diff.encode()).hexdigest()==sha(HERE/'preflight_CPU_runtime_failed_v1_20261021.py')
    def resources():
        response=session.send_request('workers','get_all',json={});response.raise_for_status()
        rows=response.json()['data']['workers'];found=False;observed=[]
        now=datetime.datetime.now(datetime.timezone.utc)
        for row in rows:
            if not row['id'].startswith('10.100.34.18-A100:gpu'):continue
            cards=set(map(int,row['id'].split(':gpu')[1].split(',')))
            if cards & {4,5,6,7}:
                assert not row.get('task'),'Physical worker intersection occupied; preserve existing task'
                age=(now-datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds()
                assert 0<=age<90
                observed.append(dict(worker=row['id'],age_seconds=age))
            found|=row['id']==WORKER
        assert found
        return dict(checked_at=now.isoformat(),overlapping_workers=observed)
    capacity=resources()
    assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='^'+NAME+'$')
    parent=Task.get_task(task_id='03225babc6c34e45b56f202190ddfcb0')
    assert str(parent.status)=='completed'
    state=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=None,status='clone_requested',
               plan=plan,expected_worker=WORKER,queue_id=QUEUE,capacity=capacity,
               actual_CPU_admission_passed=False,scientific_acceptance=False,automatic_retry_allowed=False,
               retry_authority=approval,previous_failed_task_preserved=previous.id)
    def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
    save()
    task=Task.clone(parent,name=NAME)
    state.update(task_id=task.id,status='created');save()
    script=parent.data.script.to_dict()
    script.update(repository='',entry_point='preflight_CPU_runtime.py',working_dir='.',diff=source)
    response=session.send_request('tasks','edit',json={'task':task.id,'script':script});response.raise_for_status()
    assert response.json()['meta']['result_code']==200
    task.set_parameters({'General/plan':json.dumps(plan,sort_keys=True,separators=(',',':'))})
    task.set_tags(['CPU-only','A100-input-runtime-admission','full46-no-output-verification','preserve-teacher3407'])
    for key,path in files.items():
        assert task.upload_artifact(key,artifact_object=path,wait_on_upload=True)
        task.reload();a=task.artifacts[key]
        assert a.hash==assets[key]['sha256'] and a.size==assets[key]['bytes']
        state.setdefault('uploaded_assets',[]).append(key);save()
    task.reload()
    assert task.data.script.diff==source and json.loads(task.get_parameters()['General/plan'])==plan
    assert task.data.to_dict()['container']==parent.data.to_dict()['container']
    state['capacity']=resources();state['status']='enqueue_requested';save()
    Task.enqueue(task,queue_id=QUEUE)
    task.reload();state.update(status=str(task.status),enqueued_at=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    print(json.dumps(dict(task_id=task.id,status=state['status'],expected_worker=WORKER,scientific_acceptance=False)))


if __name__=='__main__':main()
