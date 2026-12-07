"""CPU pipeline control only, fresh physical admission and explicit authority."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
PARENT = '8dd3bf0dcf064ac8b9e77606f80fd542'
WORKER = 'ubuntu26-2:gpu0,1,2,3,4,5,6,7'
Q8 = '9f096a047a6c426fae3650186aebd8ff'
Q4 = 'fba9d89ec29e485a9f35df12dd7639ad'
EXPECTED = {WORKER, 'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
BOOTSTRAP_SHA = 'eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df'
PACKAGE_SHA = '69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303'


def worker_gate(workers, now):
    own = {w['id']: w for w in workers if w['id'].startswith('ubuntu26-2:')}
    assert set(own) == EXPECTED, 'missing or unknown physical worker view'
    for w in own.values():
        stamp = datetime.datetime.fromisoformat(w['last_activity_time'].replace('Z', '+00:00'))
        assert 0 <= (now - stamp).total_seconds() < 180, 'stale worker observation'
        assert not w.get('task'), 'preserve existing task on overlapping physical GPUs'
    consumers = {w['id'] for w in workers if any(q['id'] == Q8 for q in w.get('queues', []))}
    assert consumers == {WORKER}, 'queue can dispatch to an unintended worker'
    assert any(q['id'] == Q4 for q in own['ubuntu26-2:gpu0,1,2,3']['queues'])
    assert any(q['id'] == Q4 for q in own['ubuntu26-2:gpu4,5,6,7']['queues'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--explicit-CPU-GC-worker-once-approved', action='store_true')
    args = ap.parse_args()
    if not args.explicit_CPU_GC_worker_once_approved or __import__('sys').flags.optimize:
        raise RuntimeError('explicit CPU boundary authority and enabled assertions required')
    grant=json.loads((HERE/'specific-gc-control-authorization.json').read_bytes())
    assert grant['human_approved'] is True and grant['package_sha256']=='69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303' and grant['package_bytes']==112640
    assert grant['destination']=='http://10.100.34.118:8081' and grant['publication_once'] is True and grant['CPU_GC_worker_control_once'] is True
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    def api(service, action, body):
        r = Session().send_request(service, action, json=body)
        r.raise_for_status(); j = r.json(); assert j['meta']['result_code'] == 200
        return j['data']
    rec = HERE / 'gc-execution-once.json'
    with (HERE / 'gc-execution-once.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not rec.exists(), 'preserve existing attempt; never auto retry'
        pub = json.loads((HERE / 'gc-publication-once.json').read_bytes())
        assert pub['stage'] == 'completed' and pub['full_SHA_readback_passed'] is True
        assert pub['sha256'] == PACKAGE_SHA and pub['bytes'] == 112640
        publisher = Task.get_task(task_id=pub['task_id']); publisher.reload()
        assert str(publisher.status) == 'completed'
        artifact = publisher.artifacts['gc-worker-pipeline-candidate']
        assert artifact.hash == PACKAGE_SHA and artifact.size == 112640
        source = (HERE / 'gc-only-clearml-bootstrap.py').read_text()
        assert hashlib.sha256(source.encode()).hexdigest() == BOOTSTRAP_SHA
        workers = api('workers', 'get_all', {})['workers']
        worker_gate(workers, datetime.datetime.now(datetime.timezone.utc))
        for queue in [Q4, Q8]:
            assert not api('queues', 'get_by_id', {'queue': queue})['queue'].get('entries'), 'preserve queued work'
        parent = Task.get_task(task_id=PARENT); parent.reload()
        assert str(parent.status) == 'failed', 'original diagnostic failure must remain preserved'
        assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest() == 'd31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687'
        state = {'started_at': datetime.datetime.now().astimezone().isoformat(),
            'stage': 'create_requested', 'task_id': None, 'publication_task': publisher.id,
            'worker': WORKER, 'queue': Q8, 'bootstrap_sha256': BOOTSTRAP_SHA,
            'scope': 'fused versus GC Linux24workers per logical rank,64unique batches384samples each; up to9984prefetch sample fetches; no model or optimizer; not192concurrent',
            'this_CPU_control_consumes_model_retry_authority': False, 'new_model_retry_authorized': False,
            'actual_container_resources_admitted': False, 'teacher_modified': False}
        def save():
            rec.write_text(json.dumps(state, indent=2) + '\n')
        save()
        try:
            task = Task.clone(source_task=parent,
                name='SparseCoop fused versus fork GC24worker Linux pipeline report-path-fix once 20261101')
            state['task_id'] = task.id; save()
            script = parent.data.script.to_dict()
            script.update(repository='', working_dir='.', entry_point='gc_pipeline_bootstrap.py', diff=source)
            api('tasks', 'edit', {'task': task.id, 'script': script})
            task.set_parameters({'General/gc_pipeline_publication_task': publisher.id,
                                 'General/gc_pipeline_once_authorized': 'yes'})
            task.output_uri = 'http://10.100.34.118:8081'
            task.reload()
            assert task.data.script.diff == source
            assert task.data.to_dict()['container'] == parent.data.to_dict()['container']
            state['stage'] = 'enqueue_requested'; save()
            Task.enqueue(task, queue_id=Q8)
            task.reload(); state.update(stage='submitted', status=str(task.status)); save()
            print(json.dumps(state))
        except BaseException as exc:
            state.update(stage='error_preserve_same_attempt', error=repr(exc)); save()
            raise


if __name__ == '__main__':
    main()
