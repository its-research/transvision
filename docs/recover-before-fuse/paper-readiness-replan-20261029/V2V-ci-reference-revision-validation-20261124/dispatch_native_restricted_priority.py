"""Transfer independently accepted native teacher shards and fit priority cohorts."""
import argparse
import ast
from fcntl import flock, LOCK_EX
import hashlib
from inspect import getsource
import json
import math
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT, asset
from dispatch_native_restricted_teacher import PLAN, REGISTRY as TEACHERS, canonical
from export_native_restricted_priority_training import native_partition, check_shards, validate_readback
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

OUTPUT = OUT/'restricted-teacher'
REGISTRY = ROOT/'native-restricted-priority-dispatch.json'
EPOCHS = 10


def write_receipt(path, data):
    with TemporaryDirectory(dir=path.parent, prefix='.receipt-') as temp:
        pending = Path(temp)/path.name
        pending.write_bytes(canonical(data) + b'\n')
        pending.replace(path)


def native_input(group):
    path = OUTPUT/f'cohort{group}-priority-training'
    release = OUTPUT/f'cohort{group}-trace-readback.json'
    manifest = json.loads((path/'manifest.json').read_bytes())
    proof, plan = (json.loads(p.read_bytes()) for p in (release, PLAN))
    row = plan['groups'][group]
    validate_readback(proof, row)
    native = manifest['native_restricted_teacher']
    assert manifest['full_official_train_trace'] is True and manifest['fixture'] is False and manifest['split'] == 'train'
    assert (native['seed'], native['delay_us']) == (row['seed'], row['delay_us'])
    assert (native['teacher_readback_sha256'], native['input_plan_sha256']) == (digest(release), digest(PLAN))
    assert native['ci_source_sha256'] == plan['runtime_ci_source']['sha256']
    assert native['schedule_sha256'] == row['schedule']['sha256']
    assert manifest['replay_receipt_sha256'] == proof['replay_receipt_sha256']
    for target, source in (('teacher_task','task'), ('teacher_script_sha256','teacher_script_sha256'),
                           ('evidence_sha256','evidence_sha256')):
        assert native[target] == proof[source]
    fit, held, recordings, partition = native_partition(row['sequences'])
    assert native['train_partition_sha256'] == partition and native['original_sequence_to_name_group'] == recordings
    assert native['fit_and_holdout'] == check_shards(path, manifest, proof['sequences'], fit, held)
    files = {'manifest.json': path/'manifest.json', 'teacher-readback.json': release}
    files.update((record['path'], path/record['path']) for record in manifest['shards'])
    return manifest, files


def upload(group):
    from clearml import Task
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit

    manifest, files = native_input(group)
    manifest_pin = digest(files['manifest.json'])
    marker = OUTPUT/f'cohort{group}-priority-upload.json'
    if marker.exists():
        previous = json.loads(marker.read_bytes())
        if previous['manifest_sha256'] != manifest_pin or previous['state'] != 'uploaded':
            raise ValueError('existing native priority upload requires reconciliation')
        print(previous, flush=True)
        return
    host = Session.get_files_server_host()
    assert urlsplit(host).hostname in {'10.100.34.118', '10.100.35.118'}
    with TemporaryDirectory(dir=OUTPUT, prefix='priority-transfer-') as tmp:
        path = Path(tmp)/f'priority-data-{group}.tar.gz'
        with tarfile.open(path, 'w:gz', compresslevel=2) as bundle:
            for name, value in sorted(files.items()):
                bundle.add(value, arcname=name, recursive=False)
        task = Task.init(project_name='Thesis/Recover-Before-Fuse/Training',
                         task_name=f'V2V verified restricted priority data {group} {manifest_pin[:12]}',
                         reuse_last_task_id=False, output_uri=host, auto_connect_frameworks=False)
        key = 'restricted-priority-data'
        receipt = dict(task=task.id, key=key, bytes=path.stat().st_size, sha256=digest(path),
                       group=group, manifest_sha256=manifest_pin, state='uploading',
                       native=manifest['native_restricted_teacher'])
        write_receipt(marker, receipt)
        assert task.upload_artifact(key, path, wait_on_upload=True)
        task.close()
    receipt['state'] = 'uploaded'
    write_receipt(marker, receipt)
    print('RESTRICTED_PRIORITY_DATA_UPLOADED', group, receipt['task'], flush=True)


WORKER = r"""
from concurrent.futures import ThreadPoolExecutor

def extract(asset, destination):
    destination.mkdir()
    with tarfile.open(download(asset)) as archive:
        archive.extractall(destination, filter='data')


def run(group, root):
    spec = INPUT['groups'][group]
    base = root/f'case-{group}'
    base.mkdir()
    data, code = base/'data', root/'code'
    extract(spec['asset'], data)
    manifest = data/'manifest.json'
    assert sha(manifest) == spec['manifest_sha256']
    assumed = json.loads(manifest.read_bytes())
    native = assumed['native_restricted_teacher']
    assert native == spec['native'] and assumed['full_official_train_trace'] is True and assumed['fixture'] is False
    assert sha(data/'teacher-readback.json') == native['teacher_readback_sha256']
    for row in assumed['shards']:
        path = (data/row['path']).resolve(strict=True)
        assert path.parent == data and sha(path) == row['sha256']
    output = base/'fit'
    runner = code/'tools/event_track_v2x/train_paper_priority.py'
    launch = '''
import runpy, sys, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
    command = [sys.executable, '-c', launch, str(runner), 'fit', '--data', str(data),
               '--manifest-sha256', sha(manifest), '--output', str(output), '--epochs', str(EPOCHS)]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    with subprocess.Popen(command, cwd=code, env=env) as child:
        print('RESTRICTED_PRIORITY_PROCESS_STARTED', group, native['seed'], native['delay_us'], child.pid, flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)
    receipt = json.loads((output/'receipt.json').read_bytes())
    run_pin, = receipt['seeds']
    assert receipt['status'] == 'complete' and run_pin['seed'] == native['seed']
    checkpoint = output/str(native['seed'])/'checkpoint.json'
    info = json.loads(checkpoint.read_bytes())
    assert (sha(checkpoint), info['training_manifest_sha256']) == (run_pin['checkpoint_sha256'], spec['manifest_sha256'])
    assert info['native_restricted_teacher'] == native
    archive = base/f'priority-{group}.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
        tar.add(output, arcname='fit')
    return group, archive, dict(group=group, input_sha256=spec['manifest_sha256'],
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size, **run_pin)


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES))>=2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
        task_name='V2V native restricted priority fit', auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-restricted-priority-', dir='/clearml_agent_cache') as tmp:
        root = Path(tmp).resolve()
        code = root/'code'
        extract(INPUT['code'], code)
        for path, source in OVERRIDES.items():
            (code/path).write_bytes(source.encode())
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography==46.0.3'], check=True)
        failed = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(run, group, root): group for group in CASES}
            for future in as_completed(pending):
                try:
                    group, archive, receipt = future.result()
                    assert task.upload_artifact(f'restricted-priority-{group}', archive, wait_on_upload=True)
                    path = archive.with_suffix('.json')
                    path.write_bytes(canonical(dict(receipt, task=task.id)))
                    assert task.upload_artifact(f'restricted-priority-receipt-{group}', path, wait_on_upload=True)
                    print('RESTRICTED_PRIORITY_ARCHIVED', group, receipt['checkpoint_sha256'], flush=True)
                except Exception as error:
                    failed.append(pending[future])
                    print('RESTRICTED_PRIORITY_FAILED', pending[future], repr(error), flush=True)
        if failed:
            raise RuntimeError(f'restricted priority cohorts failed: {failed}')
    task.close()
"""


def program(groups, inputs, overrides):
    assert 2 <= len(set(groups)) <= 4 and len(groups) == len(set(groups))
    text = PREAMBLE.replace('[1337, 2027, 3407]', repr(groups))
    text = text.replace('__INPUT__', repr(inputs)).replace('__OVERRIDES__', repr(overrides))
    text += f'\nEPOCHS = {EPOCHS}\n\n' + getsource(canonical) + WORKER
    compile(text, 'native_restricted_priority_worker.py', 'exec')
    require_batch(dict(name='V2V native restricted priority fit', script=dict(diff=text)))
    return text


def teacher_overlays(client, groups):
    input_plan = json.loads(PLAN.read_bytes())
    registry = json.loads(TEACHERS.read_bytes())
    matches = {}
    for group, data in groups.items():
        row, = [r for r in registry if group in r['groups']]
        native = data['native']
        assert (native['teacher_task'], native['teacher_script_sha256']) == (row['task'], row['script_sha256'])
        if row['task'] in matches:
            continue
        task = client.get_task(row['task'])
        assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == row['script_sha256']
        tree = ast.parse(task['script']['diff'])
        overrides, = (ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'OVERRIDES')
        assert {p: hashlib.sha256(s.encode()).hexdigest() for p,s in overrides.items()} == row['witness_source_sha256']
        matches[row['task']] = overrides
    stable = next(iter(matches.values()))
    assert all(stable == other for other in matches.values())
    path = 'tools/event_track_v2x/train_paper_priority.py'
    return input_plan['assets']['code'], dict(stable, **{path: (ROOT.parents[3]/path).read_text()})


def fitting_groups(ready, remaining):
    count = min(4, len(ready))
    if len(remaining) - count == 1:
        count -= 1
    return sorted(ready)[:count] if count >= 2 else []


def dispatch(enqueue, *, client=None, queue=None, quiet=False):
    client = CoverageReader() if client is None else client
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        previous = json.loads(REGISTRY.read_bytes()) if REGISTRY.exists() else []
        if enqueue and queue is None:
            queue = idle_queue(client)
            if queue is None:
                if not quiet:
                    print('RESTRICTED_PRIORITY_WAITING_FOR_IDLE_QUARTET')
                return
        for row in previous:
            task = client.get_task(row['task'])
            if queue and task['status'] == 'created':
                assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == row['source_sha256']
                client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
                print('RESTRICTED_PRIORITY_ENQUEUED', task['id'], queue['name'], flush=True)
                return row
        remaining = set(range(9)) - {g for r in previous for g in r['groups']}
        ready = {}
        for group in sorted(remaining):
            marker = OUTPUT/f'cohort{group}-priority-upload.json'
            if not marker.exists():
                continue
            uploaded = json.loads(marker.read_bytes())
            if uploaded['state'] != 'uploaded':
                continue
            task = client.get_task(uploaded['task'])
            if task['status'] != 'completed':
                continue
            record = asset(task, uploaded['key'])
            assert (record['bytes'], record['sha256']) == (uploaded['bytes'], uploaded['sha256'])
            ready[group] = dict(asset=record, manifest_sha256=uploaded['manifest_sha256'], native=uploaded['native'])
        selected = fitting_groups(ready, remaining)
        if not selected:
            if not quiet:
                print('RESTRICTED_PRIORITY_WAITING_FOR_VERIFIED_EXPORTS', len(ready))
            return
        chosen = {i: ready[i] for i in selected}
        code, overlays = teacher_overlays(client, chosen)
        source = program(selected, dict(code=code, groups=chosen), overlays)
        pin = hashlib.sha256(source.encode()).hexdigest()
        task = register_derived_task(client, client.get_task(PARENT),
            'V2V native restricted priority fit '+pin[:12], 'native_restricted_priority_worker.py', source)
        row = dict(task=task['id'], groups=selected, inputs=chosen, source_sha256=pin, epochs=EPOCHS)
        previous.append(row)
        write_receipt(REGISTRY, previous)
        if queue and task['status'] == 'created':
            client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
        print(row, flush=True)
        return row


def verify_fit(folder, expected, receipt, epochs):
    from tools.event_track_v2x import rbf_independent_recovery_off_learned_trajectory as oracle

    native = expected['native']
    seed = native['seed']
    fit_plan = folder/'plan.json'
    plan = json.loads(fit_plan.read_bytes())
    checkpoint = folder/str(seed)/'checkpoint.json'
    document = json.loads(checkpoint.read_bytes())
    evidence = json.loads((folder/'receipt.json').read_bytes())
    history = [json.loads(line) for line in (checkpoint.parent/'epochs.jsonl').read_bytes().splitlines()]
    fits = native['fit_and_holdout']['fit']
    held = native['fit_and_holdout']['holdout']
    assert (digest(checkpoint), document['seed']) == (receipt['checkpoint_sha256'], seed)
    assert plan['manifest_sha256'] == document['training_manifest_sha256'] == expected['manifest_sha256']
    assert document['plan_sha256'] == digest(fit_plan) and document['native_restricted_teacher'] == native
    assert document['full_official_train_trace'] is True and document['head_fit_includes_holdout'] is False
    assert plan['epochs'] == epochs and plan['seeds'] == [seed]
    assert plan['fit_sequences'] == document['fit_sequences'] == fits['sequences']
    assert plan['holdout_sequences'] == document['holdout_sequences'] == held['sequences']
    assert [row['epoch'] for row in history] == list(range(1, epochs+1))
    for row in history:
        assert (row['fit_groups'], row['holdout_groups']) == (fits['groups'], held['groups'])
        assert row['official_validation_or_test_read'] is False
        assert all(math.isfinite(row[k]) for k in ('training_mse', 'train_sequence_holdout_mse'))
    best = min(history, key=lambda row: (row['train_sequence_holdout_mse'], row['epoch']))
    assert (document['selected_epoch'], document['selected_train_holdout_mse']) == (best['epoch'], best['train_sequence_holdout_mse'])
    assert document['official_validation_or_test_used_for_selection'] is False
    _, signature = oracle.policy_weights(checkpoint.parent/'weights.npz', document['weights_sha256'])
    assert signature == document['policy_signature'] == receipt['policy_signature']
    assert signature != document['initial_policy_signature']
    assert evidence['status'] == 'complete' and evidence['seeds'] == [{key: receipt[key]
        for key in ('seed', 'checkpoint_sha256', 'policy_signature')}]
    return dict(native=native, checkpoint_sha256=digest(checkpoint), weights_sha256=document['weights_sha256'],
                policy_signature=signature, fit_epochs=epochs, selected_epoch=best['epoch'],
                holdout_mse=best['train_sequence_holdout_mse'], weight_readback_verified=True)


def collect(group):
    job, = [r for r in json.loads(REGISTRY.read_bytes()) if group in r['groups']]
    client = CoverageReader()
    task = client.get_task(job['task'])
    assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == job['source_sha256']
    archive = metadata_for(task, f'restricted-priority-{group}')
    meta = metadata_for(task, f'restricted-priority-receipt-{group}')
    data = client.read_artifact(meta)
    assert (len(data), hashlib.sha256(data).hexdigest()) == (meta['content_size'], meta['hash'])
    receipt = json.loads(data)
    expected = job['inputs'][str(group)]
    assert (receipt['task'], receipt['group'], receipt['input_sha256']) == (task['id'], group, expected['manifest_sha256'])
    assert (receipt['archive_sha256'], receipt['archive_bytes']) == (archive['hash'], archive['content_size'])
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        work = Path(tmp)
        packed = work/'fit.tar.gz'
        download_verified(client, archive, packed)
        with tarfile.open(packed) as tar:
            tar.extractall(work, filter='data')
        result = verify_fit(work/'fit', expected, receipt, job['epochs'])
    target = OUTPUT/f'cohort{group}-priority-fit-readback.json'
    write_receipt(target, dict(result, task=task['id'], group=group, input_sha256=receipt['input_sha256'],
                              archive_sha256=archive['hash'], receipt_sha256=meta['hash']))
    print(target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--upload', type=int, choices=range(9))
    action.add_argument('--enqueue', action='store_true')
    action.add_argument('--collect', type=int, choices=range(9))
    args = parser.parse_args()
    if args.upload is not None:
        upload(args.upload)
    elif args.collect is not None:
        collect(args.collect)
    else:
        dispatch(args.enqueue)
