"""Dispatch native learned pair delay cohorts after independent model binding."""
import argparse
import json
from pathlib import Path

from collect_native_clearml import CoverageReader, OUT
from dispatch_native_pair_binding import asset, PARENT, ROOT, SEEDS
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

# Reuse the binding worker's pinned storage loader. Runtime overrides below
# promote the same native cache and model loader through the replay entry point.
from dispatch_native_pair_binding import WORKER as BIND_WORKER

PREAMBLE = BIND_WORKER.split('\n\ndef run(seed):', 1)[0]
REPLAY = """

def run(group):
    root = Path(os.environ['LEARNED_ROOT'])
    subprocess.run([sys.executable, str(root/'run_native_learned_ci.py'), str(group), str(root), '--method', METHOD], cwd=root, check=True)
    folder = root/f'output-{group}'
    archive = root/f'{METHOD.lower()}-{group}.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
        tar.add(folder, arcname='output')
    return group, archive


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES)) >= 2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference', task_name='V2V native learned+CI',
                     auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-learned-delay-') as work:
        root = Path(work)
        with tarfile.open(download(INPUT['native_assets'])) as tar:
            tar.extractall(root, filter='data')
        for seed, spec in INPUT['models'].items():
            folder = root/f'bound-{seed}'
            folder.mkdir()
            with tarfile.open(download(spec)) as tar:
                tar.extractall(folder, filter='data')
        for name, content in OVERRIDES.items():
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography'], check=True)
        os.environ['LEARNED_ROOT'] = str(root)
        os.environ['PYTHONPATH'] = str(root)
        failed = []
        with ProcessPoolExecutor(4) as pool:
            futures = {pool.submit(run, group): group for group in CASES}
            for future in as_completed(futures):
                try:
                    group, archive = future.result()
                    assert task.upload_artifact(f'{METHOD.lower()}-{group}', archive, wait_on_upload=True)
                    print(f'NATIVE_PAIR_ARCHIVED {METHOD} {group}', flush=True)
                except Exception as exc:
                    failed.append(futures[future])
                    print(f'NATIVE_PAIR_FAILED {METHOD} {futures[future]} {exc!r}', flush=True)
        if failed:
            raise RuntimeError(f'failed learned+CI cohorts {failed}')
    task.close()
"""


def worker_program(groups, inputs, method='learned-ci'):
    files = ('tools/event_track_v2x/run_paper_pair_baselines.py',
             'transvision/models/event_track_v2x/paper_pair_baselines.py',
             'transvision/models/event_track_v2x/prediction_features.py',
             'transvision/models/event_track_v2x/tracking_v2.py')
    overrides = {f: (ROOT.parents[3]/f).read_text() for f in files}
    overrides['run_native_learned_ci.py'] = (ROOT/'run_native_learned_ci.py').read_text()
    code = PREAMBLE.replace('[1337, 2027, 3407]', repr(groups)).replace('__INPUT__', repr(inputs))
    code = code.replace('__OVERRIDES__', repr(overrides)) + f'\nMETHOD = {method!r}\n' + REPLAY
    compile(code, 'native_learned_ci_worker.py', 'exec')
    return code


def idle_queue(client, admitted_3090=()):
    queues = client._api('queues.get_all', {'name': '^GPU4-(5090|2080ti|A100|3090)$'})['queues']
    workers = client._api('workers.get_all', {'last_seen': 180})['workers']
    priority = ('GPU4-5090', 'GPU4-2080ti', 'GPU4-A100', 'GPU4-3090')
    restricted = {
        # These exact quartets completed on the pinned image in tasks
        # c8e22daf64604019b534a8d52520e6d0 and c92aa0832f0d4ea9bcd97f7d511aaeea.
        'GPU4-A100': {'10.100.34.18-A100:gpu0,1,2,3', '10.100.34.18-A100:gpu4,5,6,7'},
        'GPU4-3090': set(admitted_3090),
    }

    def allocation(w):
        host, _, devices = w['id'].partition(':gpu')
        return host, set(devices.split(','))

    active = [allocation(w) for w in workers if w.get('task')]
    for queue in sorted(queues, key=lambda q: priority.index(q['name'])):
        if queue.get('entries'):
            continue
        listeners = [w for w in workers if not w.get('task')
                     and any(q['id'] == queue['id'] for q in w['queues'])]
        allowed = restricted.get(queue['name'])
        if allowed is not None and any(w['id'] not in allowed for w in listeners):
            continue
        # ClearML may assign this queue to any idle listener.
        candidates = [allocation(w) for w in listeners]
        if candidates and all(len(devices) == 4
                and not any(peer == host and devices & occupied for peer, occupied in active)
                for host, devices in candidates):
            return queue
    return None


def main(admitted_3090=(), replace_failed=None, method='learned-ci'):
    registry = ROOT/f'{method.lower()}-nine-dispatch.json'
    jobs = json.loads(registry.read_bytes()) if registry.exists() else []
    if replace_failed:
        previous, = [j for j in jobs if j['task'] == replace_failed]
        groups = previous['groups']
    else:
        groups = next((g for g in ([0, 1, 2, 3], [4, 5, 6, 7, 8]) if not any(j['groups'] == g for j in jobs)), None)
    if groups is None:
        return
    marker = ROOT/'pair-binding-dispatch.json'
    if not marker.exists():
        print('waiting for pair binding registration')
        return
    client = CoverageReader()
    if replace_failed:
        failed = client._api('tasks.get_by_id', {'task': replace_failed})['task']
        if failed['status'] != 'failed' or failed.get('execution', {}).get('artifacts'):
            raise ValueError('Replacement requires a failed replay with no archived groups')
    binding = client._api('tasks.get_by_id', {'task': json.loads(marker.read_bytes())['task']})['task']
    if binding['status'] != 'completed':
        print('pair binding status', binding['status'])
        return
    queue = idle_queue(client, admitted_3090)
    if not queue:
        print('waiting for an idle four-GPU worker')
        return
    owner = json.loads((OUT/'m1-upload.json').read_bytes())['task']
    inputs = dict(native_assets=asset(client.get_task(owner), 'm1-inputs'),
                  models={seed: asset(binding, f'pair-bound-{seed}') for seed in SEEDS})
    program = worker_program(groups, inputs, method)
    label = 'learned CI' if method == 'learned-ci' else method
    title = f'V2V native {label} delay groups ' + ' '.join(map(str, groups))
    if replace_failed:
        title += ' replaces ' + replace_failed[:8]
    job = register_derived_task(client, client.get_task(PARENT), title,
                                'native_learned_ci_worker.py', program)
    require_batch(job)
    if job['status'] == 'created':
        client._api('tasks.enqueue', {'task': job['id'], 'queue': queue['id']})
    row = dict(task=job['id'], groups=groups, queue=queue['name'])
    if replace_failed:
        row['previous_attempt'] = replace_failed
        jobs[jobs.index(previous)] = row
    else:
        jobs.append(row)
    pending = registry.with_suffix('.partial')
    pending.write_text(json.dumps(jobs, indent=2) + '\n')
    pending.replace(registry)
    print(row, flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('learned-ci', 'M0', 'M2', 'M3', 'M4'), default='learned-ci')
    main(method=parser.parse_args().method)
