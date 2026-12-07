"""Evaluate auxiliary BEV metrics directly from accepted native metric archives."""
import argparse
import json

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import NATIVE_METHODS as ABLATIONS
from collect_native_clearml import CoverageReader, OUT
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT, asset
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest
from stage_native_trackeval_runtime import verified_asset
from v2v_worker_batch import require_batch

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)

ENGINE = ('_timing.py', 'utils.py', 'metrics/_base_metric.py', 'metrics/hota.py', 'metrics/identity.py')
ENGINE_ROOT = OUT.parent / 'runtimes/original-sidecar-evaluation-py310-20261028/lib/python3.10/site-packages/trackeval'
WORKER = """

def install_metrics_runtime(root, deps):
    runtime = WHEELHOUSE
    pip = [sys.executable,'-m','pip','install','--target',str(deps)]
    if runtime is None:
        subprocess.run([*pip,'numpy==1.26.4','scipy==1.13.1','shapely==2.0.7'],check=True)
        return
    import platform

    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert platform.python_implementation() == 'CPython' and sys.version_info[:2] == (3,12)
    sources = root/'wheelhouse'
    sources.mkdir()
    with tarfile.open(download(runtime['asset'])) as bundle:
        members = bundle.getmembers()
        assert len(members) == len(runtime['members'])
        assert {m.name for m in members} == runtime['members'].keys()
        assert all(m.isfile() and Path(m.name).name == m.name for m in members)
        bundle.extractall(sources, filter='data')
    for name, pin in runtime['members'].items():
        assert sha(sources/name) == pin
    subprocess.run([*pip, '--no-index', '--only-binary=:all:', '--require-hashes',
                    '--find-links',str(sources), '-r',str(sources/'requirements.txt')],check=True)
    print('NATIVE_TRACKEVAL_OFFLINE_RUNTIME_READY', runtime['asset']['sha256'], flush=True)


def native_inputs(group,base,spec):
    kit = 'AB3DMOT/scripts/KITTI'
    gt_dir = kit + '/v2v4real_val_label'
    pred_dir = 'AB3DMOT/results/v2v4real/rbf_vehicle/data_0'
    with tarfile.open(download(spec['archive'])) as tar:
        def extract(name, destination, expected):
            with tar.extractfile('formal/' + name) as source:
                raw = source.read()
            assert hashlib.sha256(raw).hexdigest() == expected
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)

        extract('report.json', base/'report.json', spec['report_sha256'])
        report = json.loads((base/'report.json').read_bytes())
        hashes = report['artifacts']
        seqmap = kit + '/v2v4real_val_evaluate_tracking.seqmap.val'
        extract(seqmap, base/'seqmap', hashes[seqmap])
        frames = {f.split()[0]: int(f.split()[3])+1 for f in (base/'seqmap').read_text().splitlines()}
        assert frames == spec['frames'] and sum(frames.values()) == 1993
        files = {}
        for seq in frames:
            gt = f'{gt_dir}/{seq}.txt'
            pred = f'{pred_dir}/{seq}.txt'
            assert hashes[gt] == spec['gt'][seq]
            for role, name in (('gt', gt), ('pred', pred)):
                dest = f'{role}/{seq}.txt'
                extract(name, base/dest, hashes[name])
                files[dest] = hashes[name]
    metadata = dict(files=files, frames=frames)
    manifest = base/'trackeval-inputs.json'
    manifest.write_text(json.dumps({str(group): metadata}))
    return manifest


def run(group):
    root = Path(os.environ['TRACK_ROOT'])
    base = root / f'cohort{group}'
    spec = INPUT[group]
    manifest = root/'inputs.json' if METHOD=='main' else native_inputs(group,base,spec)
    subprocess.run([sys.executable,str(root/'evaluate.py'),str(group),str(root),
                    str(manifest)],check=True)
    result = root / f'trackeval-{group}.json'
    row = json.loads(result.read_bytes())
    row.update(method=METHOD,native_archive_sha256=spec['archive']['sha256'])
    if METHOD=='main':
        assert row['input']==spec['input']
        row['prior_trackeval_receipt_sha256']=spec['receipt_sha256']
    else:
        row['formal_receipt_sha256']=spec['receipt_sha256']
    result.write_text(json.dumps(row, indent=2))
    return group, result


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES)) >= 2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name=f'V2V {METHOD} auxiliary BEV TrackEval',auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-pair-trackeval-') as scratch:
        root = Path(scratch)
        if METHOD=='main':
            with tarfile.open(download(INPUT[CASES[0]]['archive'])) as tar:
                tar.extractall(root,filter='data')
        for name, source in OVERRIDES.items():
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        deps = root/'deps'
        install_metrics_runtime(root, deps)
        os.environ.update(TRACK_ROOT=str(root), PYTHONPATH=str(deps)+os.pathsep+str(root),
                          OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        control_code = "from control import validate; from pathlib import Path; import json; print(json.dumps(validate(Path('.'))))"
        validated = subprocess.check_output([sys.executable,'-c',control_code],cwd=root)
        proof = root/'adapter-validation.json'
        if WHEELHOUSE is not None:
            validated = json.loads(validated)
            validated['offline_wheelhouse_sha256'] = WHEELHOUSE['asset']['sha256']
            validated['offline_dependency_lock_sha256'] = WHEELHOUSE['members']['requirements.txt']
            validated = json.dumps(validated).encode()
        proof.write_bytes(validated)
        assert task.upload_artifact('adapter-validation',proof,wait_on_upload=True)
        with ProcessPoolExecutor(4) as pool:
            futures = [pool.submit(run, group) for group in CASES]
            for future in as_completed(futures):
                group, result = future.result()
                assert task.upload_artifact(f'trackeval-{group}',result,wait_on_upload=True)
                print('COHORT_TRACK_EVAL_COMPLETE',METHOD,group,flush=True)
    task.close()
"""


def main_readback_paths():
    return {group: ROOT/'trackeval-readbacks'/f'{row["task"]}-trackeval-{group}.json'
            for row in json.loads((ROOT/'trackeval-nine-dispatch.json').read_bytes())
            for group in row['groups']}


def inputs_for(client, method, groups):
    root = OUT / method.lower()
    gt = json.loads((OUT/'trackeval-inputs.json').read_bytes())
    if method=='main':
        owner = json.loads((OUT/'trackeval-upload.json').read_bytes())['task']
        archive = asset(client.get_task(owner),'trackeval-inputs')
        paths = main_readback_paths()
        return {g: dict(archive=archive,input=gt[str(g)],frames=gt[str(g)]['frames'],
                        receipt_sha256=digest(paths[g]),
                        gt={s:gt[str(g)]['files'][f'gt/{s}.txt'] for s in gt[str(g)]['frames']})
                for g in groups}
    jobs = [json.loads(p.read_bytes()) for p in root.glob(f'{method.lower()}-metric-dispatch-*.json')]
    inputs = {}
    for group in groups:
        receipt_path = root/f'cohort{group}'/'independent-metrics.json'
        if not receipt_path.exists():
            return None
        receipt = json.loads(receipt_path.read_bytes())
        job, = [j for j in jobs if j['task'] == receipt['task'] and group in j['groups']]
        archive = asset(client.get_task(job['task']), f'cohort{group}-native-files')
        assert receipt['archive_sha256'] == archive['sha256']
        main = gt[str(group)]
        inputs[group] = dict(archive=archive, report_sha256=receipt['report_sha256'],
                             receipt_sha256=digest(receipt_path), frames=main['frames'],
                             gt={s:main['files'][f'gt/{s}.txt'] for s in main['frames']})
    return inputs


def program(groups, inputs, method, wheelhouse=None):
    files = {f'trackeval/{name}': (ENGINE_ROOT/name).read_text() for name in ENGINE}
    files['evaluate.py'] = (ROOT/'evaluate_native_trackeval.py').read_text()
    files['control.py'] = (ROOT/'validate_trackeval_adapter.py').read_text()
    preamble = PREAMBLE.replace('[1337, 2027, 3407]',repr(groups))
    source = preamble.replace('__INPUT__',repr(inputs)).replace('__OVERRIDES__',repr(files))
    source += f'\nMETHOD = {method!r}\nWHEELHOUSE = {wheelhouse!r}\n' + WORKER
    compile(source,'pair_trackeval_worker.py','exec')
    return source


def main(method, groups):
    register = ROOT / f'{method.lower()}-trackeval-dispatch.json'
    jobs = json.loads(register.read_bytes()) if register.exists() else []
    if any(row['groups'] == groups for row in jobs):
        return
    client = CoverageReader()
    inputs = inputs_for(client, method, groups)
    queue = idle_queue(client)
    if not inputs or not queue:
        print('waiting for independent metric inputs and an idle four-GPU worker')
        return
    title = f'V2V {method} auxiliary BEV TrackEval groups ' + ' '.join(map(str,groups))
    wheelhouse = verified_asset(client)
    task = register_derived_task(client,client.get_task(PARENT),title,
                                 'pair_trackeval_worker.py',program(groups,inputs,method,wheelhouse))
    require_batch(task)
    if task['status'] == 'created':
        client._api('tasks.enqueue',{'task':task['id'],'queue':queue['id']})
    row = dict(task=task['id'],groups=groups,queue=queue['name'])
    if wheelhouse:
        row.update(offline_wheelhouse_sha256=wheelhouse['asset']['sha256'],
                   offline_dependency_lock_sha256=wheelhouse['members']['requirements.txt'])
    jobs.append(row)
    temporary = register.with_suffix('.partial')
    temporary.write_text(json.dumps(jobs,indent=2)+'\n')
    temporary.replace(register)
    print(row,flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('main','M0','M1','M2','M3','M4','learned-ci','geometry',*IDENTITY_METHODS))
    parser.add_argument('groups', nargs='+', type=int, choices=range(9))
    args = parser.parse_args()
    groups = sorted(set(args.groups))
    if len(groups) < 2:
        parser.error('at least two distinct cohorts are required')
    main(args.method,groups)
