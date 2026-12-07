"""Original native8-rank one-step qualification only, fresh physical admission and explicit authority."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
PARENT = '90d926aa64f44cf3b7f683aa5a57a9f2'
WORKER = 'ubuntu26-2:gpu0,1,2,3,4,5,6,7'
Q8 = '9f096a047a6c426fae3650186aebd8ff'
Q4 = 'fba9d89ec29e485a9f35df12dd7639ad'
EXPECTED = {WORKER, 'ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7'}
BOOTSTRAP_SHA = 'c59ecbc08c069a0bdb6fc50b5885e28ec3860bb8909ceb404d8d7241165157f6'
PACKAGE_SHA = 'd696191a429fdab045fc260843dea29ebe6b341c437e6df976c0f408b4b602d0'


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


def validate_new_authority(grant):
    assert grant['human_approved'] is True
    assert grant['package_sha256']==PACKAGE_SHA and grant['package_bytes']==276480
    assert grant['destination']=='http://10.100.34.118:8081'
    assert grant['publication_once'] is True and grant['native_model_retry_once'] is True
    assert grant['maximum_native_attempts']==1 and grant['full_training_authorized'] is False
    assert grant['automatic_retry'] is False
    assert type(grant['maximum_native_attempts']) is int
    assert grant['GC24_complete_proof_SHA256']=='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
    assert grant['native_configuration']=={'world_size':8,'workers_per_rank':24,'prefetch_factor':2,'per_rank_batch':6,'optimizer_steps_per_side':1,'sides':['vehicle-side','infrastructure-side']}
    assert grant['preserve_all_live_tasks'] is True and grant['new_resource_limits_added'] is False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--explicit-original-eight-rank-once-approved', action='store_true')
    args = ap.parse_args()
    if not args.explicit_original_eight_rank_once_approved or __import__('sys').flags.optimize:
        raise RuntimeError('original eight-rank one-shot authority and enabled assertions required')
    grant_path=HERE/'specific-new-publication-and-model-once-authorization.json'
    if not grant_path.is_file():raise RuntimeError('new exact package and native-model retry authority required; old once consumed')
    grant=json.loads(grant_path.read_bytes())
    validate_new_authority(grant)
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    def api(service, action, body):
        r = Session().send_request(service, action, json=body)
        r.raise_for_status(); j = r.json(); assert j['meta']['result_code'] == 200
        return j['data']
    rec = HERE / 'native-execution-once.json'
    with (HERE / 'native-execution-once.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not rec.exists(), 'preserve existing attempt; never auto retry'
        pub = json.loads((HERE / 'native-publication-once.json').read_bytes())
        assert pub['stage'] == 'completed' and pub['full_SHA_readback_passed'] is True
        assert pub['sha256'] == PACKAGE_SHA and pub['bytes'] == 276480
        publisher = Task.get_task(task_id=pub['task_id']); publisher.reload()
        assert str(publisher.status) == 'completed'
        artifact = publisher.artifacts['frozen-native-transport-candidate']
        assert artifact.hash == PACKAGE_SHA and artifact.size == 276480
        source = (HERE / 'native-eight-rank-bootstrap.py').read_text()
        assert hashlib.sha256(source.encode()).hexdigest() == BOOTSTRAP_SHA
        workers = api('workers', 'get_all', {})['workers']
        worker_gate(workers, datetime.datetime.now(datetime.timezone.utc))
        for queue in [Q4, Q8]:
            assert not api('queues', 'get_by_id', {'queue': queue})['queue'].get('entries'), 'preserve queued work'
        prior=Task.get_task(task_id='1ca6bdac80bf4ba5acd18b04e173d1ae');prior.reload()
        assert str(prior.status)=='failed', 'preserve previous failed native attempt'
        previous=Task.get_task(task_id='52442f7a2d8a45ffa88d10acaedd56a0');previous.reload()
        assert str(previous.status)=='failed', 'preserve preceding memory-attribution failure'
        cpu_control=Task.get_task(task_id='7132a4e2b01c4eb69871ce4d6c983aa8');cpu_control.reload()
        assert str(cpu_control.status)=='completed'
        assert cpu_control.artifacts['qualification-result'].hash=='3ccc43a6ccb43224bf91da32d3a2aac55bbeb6a869b5f538a8ea663d993e4217'
        latest=Task.get_task(task_id='bee9ce794b6a409da94e810ea7c5529c');latest.reload()
        assert str(latest.status)=='failed', 'Preserve the preceding fused native failure'
        GC_control=Task.get_task(task_id='49b7ee412456475d9514b7f78ccbada6');GC_control.reload()
        assert str(GC_control.status)=='completed'
        assert GC_control.artifacts['qualification-result'].hash=='3bf43ab5e7d10a790125a65515c35d9fd3ec8a058820fffc28473462e1b112ad'
        assert GC_control.artifacts['partial-or-complete-rank-reports'].hash=='857ece58d391d168e0a7854ed44bd2dac65a56e2860fa38c6a60015fec99a44d'
        parent = Task.get_task(task_id=PARENT); parent.reload()
        assert str(parent.status) == 'failed', 'original diagnostic failure must remain preserved'
        assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest() == '9adc51cff8ea92a2696cd41c539dd6680e1caad3d0b36e91590d27de68fbcd81'
        state = {'started_at': datetime.datetime.now().astimezone().isoformat(),
            'stage': 'create_requested', 'task_id': None, 'publication_task': publisher.id,
            'worker': WORKER, 'queue': Q8, 'bootstrap_sha256': BOOTSTRAP_SHA,
            'scope': 'both original native sides one-step8rank batch6 workers24 prefetch2; lossless transport; not full training',
            'original_eight_rank_once_authorization_consumed': True,
            'actual_container_resources_admitted': False, 'teacher_modified': False}
        def save():
            rec.write_text(json.dumps(state, indent=2) + '\n')
        save()
        try:
            task = Task.clone(source_task=parent,
                name='SparseCoop GC lifecycle original8rank runtime qualification once 20261102')
            state['task_id'] = task.id; save()
            script = parent.data.script.to_dict()
            script.update(repository='', working_dir='.', entry_point='native_bootstrap.py', diff=source)
            api('tasks', 'edit', {'task': task.id, 'script': script})
            task.set_parameters({'General/native_publication_task': publisher.id,
                                 'General/native_once_authorized': 'yes'})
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
