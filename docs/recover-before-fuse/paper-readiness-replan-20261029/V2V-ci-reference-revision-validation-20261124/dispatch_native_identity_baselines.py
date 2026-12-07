"""Dispatch identity-based native V2V baselines through ClearML."""
import argparse
import ast
import hashlib
import json

from audit_native_identity_baselines import CONFIGS
from collect_native_clearml import CoverageReader, OUT
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT, SEEDS, asset
from prepare_control_census import register_derived_task
from prepare_native_rbf_ablation_inputs import NATIVE_METHODS as ABLATIONS, PRIORITY_METHOD
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

METHODS = (*CONFIGS,*ABLATIONS)

WORKER = """

def run(group):
    root = Path(os.environ['IDENTITY_ROOT'])
    if 'priority' in INPUT:
        spec = INPUT['priority'][group]
        path = root/f'priority-{group}'
        path.mkdir()
        with tarfile.open(download(spec['asset'])) as bundle:
            for name in ('checkpoint.json', 'weights.npz'):
                with bundle.extractfile(f"fit/{spec['seed']}/{name}") as src, (path/name).open('xb') as dst:
                    __import__('shutil').copyfileobj(src,dst)
        assert sha(path/'checkpoint.json') == spec['pins']['priority_checkpoint_sha256']
        assert sha(path/'weights.npz') == spec['pins']['priority_weights_sha256']
        (root/f'priority-{group}.json').write_text(json.dumps(spec))
    subprocess.run([sys.executable, str(root/'run_native_identity_baseline.py'),
                    str(root), str(group), METHOD, INPUT['ci_sha256']], cwd=root, check=True)
    folder = root/f'{METHOD}-output-{group}'
    archive = root/f'{METHOD}-{group}.tar.gz'
    names = ['plan.json', 'receipt.json', 'predictions.jsonl', 'audit.jsonl',
             'timings.json', 'resources.json', 'native-identity-ci-receipt.json']
    with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
        for name in names:
            tar.add(folder/name, arcname='output/'+name)
        if MHT is not None:
            tar.add(root/'mht-runtime-receipt.json', arcname='output/mht-runtime-receipt.json')
        if 'priority' in INPUT:
            tar.add(root/f'priority-{group}'/'weights.npz', arcname='output/priority-weights.npz')
        if MHT is not None or 'priority' in INPUT:
            receipt = json.loads((folder/'receipt.json').read_bytes())
            assert len(receipt['databases']) == 9
            for record in receipt['databases'].values():
                path = folder/record['path']
                assert path.parent == folder and sha(path) == record['sha256']
                tar.add(path, arcname='output/'+path.name)
    return group, archive


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES)) >= 2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name=f'V2V native {METHOD}', auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-native-identity-') as scratch:
        root = Path(scratch)
        os.environ.update(IDENTITY_ROOT=str(root), PYTHONPATH=str(root),
                          OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-m','pip','install','cryptography==46.0.3'],check=True)
        if MHT is not None:
            # Qualify this exact container before any cohort inputs are opened.
            os.environ.update(MHT['threads'], CUDA_VISIBLE_DEVICES='')
            contract = root/'native-mht-linux-runtime-readback.json'
            contract.write_text(MHT['contract'])
            verifier = root/'verify_native_mht_runtime.py'
            verifier.write_text(MHT['verifier'])
            observed = subprocess.check_output([sys.executable, str(verifier), str(contract), MHT['sha256']])
            receipt = json.loads(observed)
            assert receipt['contract_sha256'] == MHT['sha256'] and receipt['dataset_read'] is False
            (root/'mht-runtime-receipt.json').write_bytes(observed)
            assert task.upload_artifact('mht-linux-runtime', root/'mht-runtime-receipt.json', wait_on_upload=True)
            print('NATIVE_MHT_RUNTIME_VERIFIED', receipt['runtime'], flush=True)
        for name in ('base', 'identity'):
            with tarfile.open(download(INPUT[name])) as tar:
                tar.extractall(root, filter='data')
        if 'priority' in INPUT:
            with tarfile.open(download(INPUT['priority_code'])) as tar:
                tar.extractall(root, filter='data')
            for path, data in OVERRIDES.items():
                (root/path).write_bytes(data.encode())
        for seed, source in INPUT['checkpoints'].items():
            local = root/f'identity-{seed}'
            local.mkdir()
            with tarfile.open(download(source)) as tar:
                for name in ('checkpoint.json','weights.pt'):
                    with tar.extractfile('training/final/'+name) as src, (local/name).open('xb') as dst:
                        __import__('shutil').copyfileobj(src,dst)
        failed = []
        with ProcessPoolExecutor(4) as pool:
            futures = {pool.submit(run,g):g for g in CASES}
            for future in as_completed(futures):
                try:
                    group, archive = future.result()
                    assert task.upload_artifact(f'{METHOD}-{group}', archive, wait_on_upload=True)
                    print(f'NATIVE_IDENTITY_ARCHIVED {METHOD} {group}', flush=True)
                except Exception as exc:
                    failed.append(futures[future])
                    print(f'NATIVE_IDENTITY_FAILED {METHOD} {futures[future]} {exc!r}', flush=True)
        if failed:
            raise RuntimeError(f'failed native identity cohorts {failed}')
    task.close()
"""


def inputs_for(client):
    proof = json.loads((ROOT/'native-baseline-input-audit.json').read_bytes())
    snapshot = json.loads((ROOT/'native-m1-training-current.json').read_bytes())
    staged = snapshot['identity_based_baselines']['packaged_inputs']
    local = OUT/staged['file']
    assert local.parent == OUT and digest(local) == staged['sha256']
    base = json.loads((OUT/'m1-upload.json').read_bytes())['task']
    source = asset(client.get_task(staged['clearml_task']), staged['artifact'])
    assert source['sha256'] == staged['sha256']
    trained = {seed: client.get_task(proof['identity_checkpoints'][str(seed)]['task']) for seed in SEEDS}
    assert all(task['status']=='completed' for task in trained.values())
    return dict(base=asset(client.get_task(base),'m1-inputs'), identity=source,
                checkpoints={seed:asset(task,'identity-training') for seed,task in trained.items()},
                ci_sha256=digest(ROOT.parents[3]/'transvision/models/event_track_v2x/tracking_v2.py'))


def priority_inputs(client, groups, ci_sha):
    from dispatch_native_restricted_priority import OUTPUT, REGISTRY
    from dispatch_native_restricted_teacher import PLAN

    if not REGISTRY.exists():
        return None
    registry = json.loads(REGISTRY.read_bytes())
    versions = {}
    out = {}
    for group in groups:
        proof_path = OUTPUT/f'cohort{group}-priority-fit-readback.json'
        if not proof_path.exists():
            return None
        proof = json.loads(proof_path.read_bytes())
        native = proof['native']
        job, = [row for row in registry if group in row['groups']]
        seed, delay = SEEDS[group//3], (0,100000,200000)[group%3]
        assert proof['group'] == group and proof['task'] == job['task']
        assert proof['weight_readback_verified'] is True
        assert proof['input_sha256'] == job['inputs'][str(group)]['manifest_sha256']
        assert native == job['inputs'][str(group)]['native']
        assert (native['seed'], native['delay_us'], native['ci_source_sha256']) == (seed,delay,ci_sha)
        task = client.get_task(job['task'])
        registered = asset(task, f'restricted-priority-{group}')
        assert registered['sha256'] == proof['archive_sha256']
        if task['id'] not in versions:
            script = task['script']['diff']
            assert hashlib.sha256(script.encode()).hexdigest() == job['source_sha256']
            overrides, = (ast.literal_eval(n.value) for n in ast.parse(script).body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'OVERRIDES')
            versions[task['id']] = {k:v for k,v in overrides.items() if k.startswith('transvision/')}
        out[group] = dict(seed=seed, asset=registered, pins=dict(
            priority_checkpoint_sha256=proof['checkpoint_sha256'], priority_weights_sha256=proof['weights_sha256'],
            priority_policy_signature=proof['policy_signature'], priority_training_manifest_sha256=proof['input_sha256'],
            priority_archive_sha256=registered['sha256'], priority_fit_readback_sha256=digest(proof_path)))
    stable = next(iter(versions.values()))
    assert all(stable == v for v in versions.values())
    overrides = dict(stable, **{'run_native_identity_baseline.py': (ROOT/'run_native_identity_baseline.py').read_text()})
    code = json.loads(PLAN.read_bytes())['assets']['code']
    return dict(priority=out, priority_code=code), overrides


def program(groups, inputs, method, overrides=None):
    assert method in METHODS
    source = PREAMBLE.replace('[1337, 2027, 3407]',repr(groups))
    source = source.replace('__INPUT__',repr(inputs)).replace('__OVERRIDES__',repr(overrides or {}))
    mht = None
    if method.startswith('mht-'):
        path = ROOT/'native-mht-linux-runtime-readback.json'
        contract = path.read_text()
        mht = dict(contract=contract, sha256=digest(path),
                   threads=json.loads(contract)['required_thread_environment'],
                   verifier=(ROOT/'verify_native_mht_runtime.py').read_text())
    source += f'\nMETHOD = {method!r}\nMHT = {mht!r}\n' + WORKER
    compile(source,'native_identity_worker.py','exec')
    return source


def main(method):
    registry = ROOT/f'{method}-nine-dispatch.json'
    jobs = json.loads(registry.read_bytes()) if registry.exists() else []
    groups = next((g for g in ([0,1,2,3],[4,5,6,7,8]) if not any(r['groups']==g for r in jobs)), None)
    if groups is None:
        return
    client = CoverageReader()
    queue = idle_queue(client)
    if not queue:
        return
    parent = client.get_task(PARENT)
    if method.startswith('mht-'):
        runtime = json.loads((ROOT/'native-mht-linux-runtime-readback.json').read_bytes())
        assert parent['container']['image'] == runtime['historical_runtime_probe']['image']
    inputs = inputs_for(client)
    overrides = None
    if method == PRIORITY_METHOD:
        available = priority_inputs(client, groups, inputs['ci_sha256'])
        if available is None:
            return
        extra, overrides = available
        inputs.update(extra)
    worker = program(groups,inputs,method,overrides)
    title = f'V2V native {method} official replay ' + ' '.join(map(str,groups))
    task = register_derived_task(client,parent,title,'native_identity_worker.py',worker)
    require_batch(task)
    if task['status']=='created':
        client._api('tasks.enqueue',{'task':task['id'],'queue':queue['id']})
    jobs.append(dict(task=task['id'],groups=groups,queue=queue['name']))
    tmp = registry.with_suffix('.partial')
    tmp.write_text(json.dumps(jobs,indent=2)+'\n')
    tmp.replace(registry)
    return jobs[-1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=METHODS)
    print(main(parser.parse_args().method))
