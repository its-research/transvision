"""Explicitly authorized route probe and serial training retries; never retry twice."""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import re
from pathlib import Path

from clearml import Task

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('original_deployment', ROOT.parent/'v2v-native-training-3090-deployment-20261011/deploy.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['probe', '1337', '2027', '3407'])
    args = parser.parse_args()
    with (ROOT/'authorized-dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        journal = ROOT/'authorized-submission.json'
        if journal.exists():
            state = json.loads(journal.read_bytes())
        else:
            state = dict(authority='User explicit reply 2026-10-11: 批准通路核验及逐个重跑',
                         created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         jobs={}, scientific_acceptance=False)
        assert args.stage not in state['jobs'], 'Existing intent: reconcile it; never duplicate dispatch'
        readiness = json.loads((ROOT/'candidate-readiness.json').read_bytes())
        for name, expected in readiness['files'].items():
            assert old.sha(ROOT/name) == expected, name
        owned = {j['task_id'] for j in state['jobs'].values() if 'task_id' in j}
        fleet = old.fleet(owned)
        if args.stage == 'probe':
            source = ROOT/'input_route_probe.py'
            binding = json.loads((ROOT/'input-route-probe-binding.json').read_bytes())
            params = dict(transport_probe_manifest=(ROOT/'input-route-probe-manifest.json').read_text(),
                          transport_probe_manifest_sha256=binding['manifest_sha256'])
            name = 'RBF V2V 3090 input route probe authorized 20261011'
            project = 'Thesis/Recover-Before-Fuse/Diagnostics'
            task_type = Task.TaskTypes.testing
            parent = None
        else:
            probe = state['jobs']['probe']
            admission = json.loads((ROOT/'route-probe-admission.json').read_bytes())
            assert admission['task_id'] == probe['task_id'] and admission['input_prefix_count'] == 3
            assert admission['source_sha256'] == old.sha(ROOT/'input_route_probe.py')
            assert str(Task.get_task(task_id=probe['task_id']).status) == 'completed'
            seed = int(args.stage)
            if seed != 1337:
                gate = json.loads((ROOT/'seed1337-real-training-progress.json').read_bytes())
                assert gate['task_id'] == state['jobs']['1337']['task_id']
                assert gate['actual_training_verified'] is True
                assert str(Task.get_task(task_id=gate['task_id']).status) in ('in_progress', 'completed')
                if seed == 3407:
                    assert str(Task.get_task(task_id=state['jobs']['2027']['task_id']).status) in ('queued', 'in_progress', 'completed')
            job = next(j for j in json.loads((ROOT/'candidate-recipes.json').read_bytes())['jobs'] if j['seed'] == seed)
            parent = Task.get_task(task_id=job['failed_parent_task'])
            assert str(parent.status) == 'failed'
            original = json.loads(parent.get_parameters()['General/recipe'])
            recipe = job['recipe']
            assert {k:v for k,v in recipe.items() if k not in ('consumer_sha256','input_transport')} == {k:v for k,v in original.items() if k != 'consumer_sha256'}
            asset = Task.get_task(task_id=recipe['input_bundle']['task']).artifacts[recipe['input_bundle']['key']]
            assert asset.hash == recipe['input_bundle']['sha256'] and asset.size == recipe['input_bundle']['bytes']
            assert asset.url == recipe['input_transport']['registered_url']
            source = ROOT/'native_identity_v2_transport_candidate.py'
            assert old.sha(source) == recipe['consumer_sha256']
            params = {k.removeprefix('General/'):v for k,v in parent.get_parameters().items()}
            params.update(recipe=old.canonical(recipe), recipe_sha256=job['recipe_sha256'], consumer_sha256=old.sha(source))
            assert hashlib.sha256(params['recipe'].encode()).hexdigest() == job['recipe_sha256']
            name = f'V2V native corrected-target joint identity seed{seed} authorized transport repair 20261011'
            project, task_type = old.PROJECT, Task.TaskTypes.training
        assert not Task.get_tasks(project_name=project, task_name='^'+re.escape(name)+'$'), 'Existing remote task: reconcile'
        item = dict(name=name, source_sha256=old.sha(source), status='creation_intent', fleet=fleet)
        state['jobs'][args.stage] = item
        old.save(journal, state)
        task = Task.create(project_name=project, task_name=name, task_type=task_type,
                           binary='python3.12', detect_repository=False, packages=False, add_task_init_call=False)
        item.update(task_id=task.id, status='created')
        old.save(journal, state)
        task.output_uri = 'http://10.100.34.118:8081'
        task.set_script(repository='', branch='', commit='', working_dir='.', entry_point=source.name, diff=source.read_text())
        task.set_packages(['clearml==2.1.2','numpy==1.26.4','scipy==1.14.1'])
        docker_args = '--network host --shm-size 16g -e CLEARML_AGENT_FORCE_TASK_INIT=0 -e NCCL_P2P_DISABLE=1 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e NVIDIA_TF32_OVERRIDE=0 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1'
        if parent is not None:
            container = parent.data.to_dict()['container']
            assert container['image'] == old.IMAGE and container['arguments'] == docker_args
        task.set_base_docker(old.IMAGE, docker_arguments=docker_args)
        task.set_parameters(params)
        task.add_tags(['Recover-Before-Fuse','3090-route-repair-authorized-20261011','independent-acceptance-pending'])
        task.reload()
        assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == item['source_sha256']
        actual = task.get_parameters()
        assert all(actual.get('General/'+k) == str(v) for k,v in params.items())
        old.fleet(owned | {task.id})
        item['status'] = 'enqueue_intent'
        old.save(journal, state)
        Task.enqueue(task, queue_id=old.QUEUE)
        task.reload()
        item['status'] = str(task.status)
        old.save(journal, state)
        print(json.dumps(dict(stage=args.stage, task_id=task.id, status=item['status'])), flush=True)


if __name__ == '__main__':
    main()
