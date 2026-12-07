"""Run the independent M1 geometry stage close to ClearML artifact storage."""
import argparse
import ast
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tarfile

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import (
    AUDIT as ABLATION_AUDIT, NATIVE_METHODS as ABLATIONS, PRIORITY_METHOD, replay_configuration,
)
from collect_native_clearml import CoverageReader, OUT, metadata_for
from package_native_m1_conversion import PACKAGE
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)

ROOT = Path(__file__).resolve().parent
PARENT = 'd6c93b6f6e8b429aaed97db6c44eefc4'
ORACLE_FROZEN_ROOT = Path('/Volumes/Data/test/recover-before-fuse/source-freezes')
ORACLE_REFERENCE_PINS = {
    'rbf-independent-learned-search-trajectory-v1-20261005/rbf_independent_learned_trajectory.py':
        '2309b6d9d90007ee56289aa5fc7ce4564bb475709c1eeb5cd290a5ee937c0a47',
    'rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py':
        '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9',
    'rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py':
        '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5',
    'rbf-independent-identity-forest-audit-v1-20261001/oracle.py':
        '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8',
    'rbf-independent-legal-action-search-v1-20261002/decoder.py':
        '671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a',
}


def restricted_oracle_package():
    path = ROOT.parents[3]/'tools/event_track_v2x/rbf_independent_recovery_off_learned_trajectory.py'
    engine = path.read_bytes()
    references = {}
    for name,pin in ORACLE_REFERENCE_PINS.items():
        raw = (ORACLE_FROZEN_ROOT/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        references[name] = dict(sha256=pin, source=raw.decode())
    compile(engine,path.name,'exec')
    return dict(engine=engine.decode(), engine_sha256=hashlib.sha256(engine).hexdigest(), references=references)


def artifact(task, key):
    a = metadata_for(task, key)
    return dict(task=task['id'], key=key, sha256=a['hash'], size=a['content_size'])


def worker_inputs(producer, name='INPUT'):
    # Read the inputs from this exact producer, without executing its script.
    worker = ast.parse(producer['script']['diff'])
    assignment, = [
        statement for statement in worker.body
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name
                for target in statement.targets)
    ]
    return ast.literal_eval(assignment.value)


def geometry_sources(client, producer):
    inputs = worker_inputs(producer)
    geometry = inputs['geometry']
    metadata = metadata_for(client.get_task(geometry['task']), 'geometry-inputs')
    raw = client.read_artifact(metadata)
    assert geometry['key'] == 'geometry-inputs'
    assert len(raw) == geometry['bytes'] == metadata['content_size']
    assert hashlib.sha256(raw).hexdigest() == geometry['sha256'] == metadata['hash']

    model = 'transvision/models/event_track_v2x/'
    overlay_source = model + 'tracking_v2.py'
    parallel = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
        runner = hashlib.sha256(tar.extractfile('run_native_geometry.py').read()).hexdigest()
        sources = {overlay_source:
                   hashlib.sha256(tar.extractfile(overlay_source).read()).hexdigest()}
        forest = model + 'persistent_forest.py'
        if forest in tar.getnames():
            sources[forest] = hashlib.sha256(tar.extractfile(forest).read()).hexdigest()
            if sources[forest] != '37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe':
                raise ValueError('unexpected geometry prefilter source')
        if 'run_native_geometry_parallel.py' in tar.getnames():
            parallel = dict(
                sequence_parallel_runner_sha256=hashlib.sha256(tar.extractfile('run_native_geometry_parallel.py').read()).hexdigest(),
                sequence_assembler_sha256=hashlib.sha256(tar.extractfile('assemble_native_sequence_replay.py').read()).hexdigest(),
                sequence_process_limit=worker_inputs(producer,'SEQUENCE_WORKERS'),
                active_cohorts=min(4,len(worker_inputs(producer,'CASES'))))
            assert 2<=parallel['sequence_process_limit']<=9
    base = inputs['base']
    archive = OUT/'native-m1.tar.gz'
    assert base['key'] == 'm1-inputs'
    assert archive.stat().st_size == base['bytes'] and digest(archive) == base['sha256']
    names = {model + name for name in (
        'exclusive_paper_runtime.py', 'exclusive_completion_tracking.py')}
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            if member.name in names:
                sources[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
    assert names <= sources.keys()
    return dict(runner_sha256=runner, replay_sources=sources,**parallel)


def identity_source_pins(client, producer, audit='native-identity-baseline-input-readback.json'):
    from package_native_identity_baselines import MODEL, FILES

    inputs = worker_inputs(producer)
    source = inputs['identity']
    metadata = metadata_for(client.get_task(source['task']), source['key'])
    raw = client.read_artifact(metadata)
    assert len(raw) == metadata['content_size'] == source['bytes']
    assert hashlib.sha256(raw).hexdigest() == metadata['hash'] == source['sha256']
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
        def member_hash(name):
            with tar.extractfile(name) as member:
                return hashlib.sha256(member.read()).hexdigest()

        ci = member_hash('v2v-ci-source.py')
        assert ci == inputs['ci_sha256']
        pins = dict(runner_sha256=member_hash('run_native_identity_baseline.py'),
                    identity_input_audit_sha256=member_hash(audit),
                    ci_source_sha256=ci, replay_sources={MODEL+name:member_hash(MODEL+name) for name in FILES})
    if 'priority' in inputs:
        code = inputs['priority_code']
        package = json.loads((ROOT/'native-resource-measurement-code-package.json').read_bytes())
        observed = metadata_for(client.get_task(code['task']), code['key'])
        assert (observed['hash'], observed['content_size']) == (code['sha256'], code['bytes'])
        assert code['sha256'] == package['archive_sha256']
        overlay = worker_inputs(producer, 'OVERRIDES')
        pins['runner_sha256'] = hashlib.sha256(overlay['run_native_identity_baseline.py'].encode()).hexdigest()
        assert package['members']['v2v-ci-source.py'] == ci
        pins['replay_sources'].update((p, h) for p, h in package['members'].items() if p.startswith(MODEL))
        pins['replay_sources'].update((p, hashlib.sha256(text.encode()).hexdigest())
                                       for p,text in overlay.items() if p.startswith(MODEL))
    return pins


def mht_runtime_pin(client, producer):
    request = worker_inputs(producer,'MHT')
    contract = json.loads(request['contract'])
    assert hashlib.sha256(request['contract'].encode()).hexdigest() == request['sha256']
    assert producer['container']['image'] == contract['historical_runtime_probe']['image']
    metadata = metadata_for(producer,'mht-linux-runtime')
    raw = client.read_artifact(metadata)
    assert len(raw)==metadata['content_size'] and hashlib.sha256(raw).hexdigest()==metadata['hash']
    receipt = json.loads(raw)
    assert receipt['contract_sha256']==request['sha256']
    assert receipt['runtime']==contract['required_runtime']
    assert receipt['thread_environment']==contract['required_thread_environment']
    assert receipt['python']==contract['historical_runtime_probe']['receipt']['python']
    assert receipt['dataset_read'] is False and receipt['metrics_computed'] is False
    return metadata['hash']


def main(groups=None, existing_asset=None, method="M1"):
    prefix = method.lower()
    client = CoverageReader()
    marker = OUT / 'm1-fixed-gt-conversion-input-upload.json'
    sha = digest(PACKAGE)
    if existing_asset is not None:
        owner = existing_asset
    elif marker.exists():
        saved = json.loads(marker.read_bytes())
        assert saved['sha256'] == sha
        owner = saved['task']
    else:
        from clearml import Task
        from clearml.backend_api.session import Session

        task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                         task_name='V2V M1 fixed official GT conversion assets', reuse_last_task_id=False,
                         output_uri=Session.get_files_server_host(), auto_connect_frameworks=False)
        assert task.upload_artifact('m1-conversion-inputs', PACKAGE, wait_on_upload=True)
        owner = task.id
        marker.write_text(json.dumps(dict(task=owner, sha256=sha)))
        task.close()
    input_asset = artifact(client.get_task(owner), 'm1-conversion-inputs')
    assert (input_asset['sha256'], input_asset['size']) == (sha, PACKAGE.stat().st_size)
    if not marker.exists():
        marker.write_text(json.dumps(dict(task=owner, sha256=sha)))
    schedule_owner = json.loads((OUT / 'm1-upload.json').read_bytes())['task']
    schedule_asset = artifact(client.get_task(schedule_owner), 'm1-inputs')

    records = ROOT / f'{prefix}-conversion-dispatch.json'
    existing = json.loads(records.read_bytes()) if records.exists() else []
    busy = set()
    for row in existing:
        task = client._api('tasks.get_by_id', {'task': row['task']})['task']
        if task['status'] in ('queued', 'in_progress', 'completed'):
            busy.update(row['groups'])
    replays = {}
    tracking_producers = {}
    for replay in json.loads((ROOT / f'{prefix}-nine-dispatch.json').read_bytes()):
        task = client._api('tasks.get_by_id', {'task': replay['task']})['task']
        keys = {a['key'] for a in task.get('execution', {}).get('artifacts', [])}
        for group in replay['groups']:
            if group not in busy and f'{prefix}-{group}' in keys:
                replays[group] = artifact(task, f'{prefix}-{group}')
                if method == 'geometry' or method in IDENTITY_METHODS:
                    tracking_producers[group] = task
    ready = sorted(replays)
    if groups is None:
        limit = 3 if len(ready) == 5 else 4
        groups = ready[:limit]
    else:
        groups = sorted(set(groups))
        if not set(groups) <= set(ready):
            print('the requested batch is already dispatched or lacks an archive', flush=True)
            return
    if len(groups) < 2:
        print('waiting for at least two available replay archives', flush=True)
        return
    from dispatch_native_learned_ci import idle_queue

    queue = idle_queue(client)
    if not queue:
        print('waiting for an idle non-overlapping four-GPU listener', flush=True)
        return
    inputs = dict(conversion=input_asset, schedules=schedule_asset, replays={g: replays[g] for g in groups})
    if method == 'geometry':
        path = ROOT/'native-baseline-input-audit.json'
        proof = json.loads(path.read_bytes())
        rows = {(r['seed'],r['delay_us']):r for r in proof['groups']}
        producers = {tracking_producers[g]['id']:tracking_producers[g] for g in groups}
        source_pins = {task_id:geometry_sources(client,task) for task_id,task in producers.items()}
        pins = {g:dict(rows[((1337,2027,3407)[g//3],(0,100000,200000)[g%3])],
                       geometry_input_audit_sha256=digest(path),reference_sha256=proof['reference_sha256'],
                       **source_pins[tracking_producers[g]['id']])
                for g in groups}
        inputs.update(method=method,geometry_pins=pins,verifier=(ROOT/'collect_native_m1.py').read_text())
    elif method in IDENTITY_METHODS:
        ablation = method in ABLATIONS
        audit_path = ROOT/(ABLATION_AUDIT if ablation else 'native-identity-baseline-input-readback.json')
        rows = json.loads(audit_path.read_bytes())['groups']
        models = json.loads((ROOT/'identity-frozen-load-readback.json').read_bytes())['readback']
        model_pins = {r['seed']:r['model_sha256'] for r in models}
        producers = {tracking_producers[g]['id']:tracking_producers[g] for g in groups}
        source_pins = {task_id:identity_source_pins(client,task,audit_path.name) for task_id,task in producers.items()}
        checkpoint_paths = {}
        if ablation:
            from audit_native_baseline_inputs import COMPOSITION, original_path

            for run in json.loads(COMPOSITION.read_bytes())['runs']:
                if run['split']=='official_test':
                    checkpoint_paths[run['seed']] = run['checkpoint']
        if method.startswith('mht-'):
            for task_id, task in producers.items():
                source_pins[task_id]['mht_runtime_receipt_sha256'] = mht_runtime_pin(client, task)
            tools = ('audit_mht_validation.py','evaluate_probabilistic_validation.py','evaluate_source_ablation_v2.py')
            paths = [f'tools/event_track_v2x/{name}' for name in tools]
            adapter = ROOT/'audit_native_mht_ledger.py'
            paths.append(adapter.relative_to(ROOT.parents[3]).as_posix())
            inputs['mht_audit_sources'] = {name:(ROOT.parents[3]/name).read_text() for name in paths}
        pins = {}
        if method == PRIORITY_METHOD:
            inputs['priority_oracle'] = restricted_oracle_package()
        for group in groups:
            seed = (1337,2027,3407)[group//3]
            delay = (0,100000,200000)[group%3]
            row = rows[f'{seed}/{delay}']
            producer = source_pins[tracking_producers[group]['id']]
            assert digest(audit_path) == producer['identity_input_audit_sha256']
            configuration = replay_configuration(row, method) if ablation else row['methods'][method]['configuration']
            pins[group] = dict(seed=seed,delay_us=delay,checkpoint_sha256=row['checkpoint_sha256'],
                               model_sha256=model_pins[seed],cache_manifest_sha256=row['cache_sha256'],
                               configuration=configuration,
                               relocated_nominal_binding=row['nominal_binding'],**producer)
            if method == PRIORITY_METHOD:
                from dispatch_native_restricted_priority import OUTPUT

                proof_path = OUTPUT/f'cohort{group}-priority-fit-readback.json'
                result = json.loads(proof_path.read_bytes())
                declared = worker_inputs(tracking_producers[group])['priority'][group]
                checked = dict(priority_checkpoint_sha256=result['checkpoint_sha256'],
                    priority_weights_sha256=result['weights_sha256'], priority_policy_signature=result['policy_signature'],
                    priority_training_manifest_sha256=result['input_sha256'], priority_archive_sha256=result['archive_sha256'],
                    priority_fit_readback_sha256=digest(proof_path))
                assert declared['pins'] == checked and result['weight_readback_verified'] is True
                pins[group]['priority'] = checked
                pins[group]['priority_oracle_sha256'] = inputs['priority_oracle']['engine_sha256']
            if ablation:
                assert checkpoint_paths[seed]['sha256']==row['checkpoint_sha256']
                model = json.loads(original_path(checkpoint_paths[seed]).read_bytes())
                assert model['model_sha256']==model_pins[seed]
                state = configuration['state']
                nodes = state['parent_limit']+1
                options = dict(max_nodes=nodes,max_pairs=nodes**2,
                               geometry_weight=model['geometry_weight'],process_noise=state['process_noise'])
                if not configuration['history_features']:
                    options['history_enabled'] = False
                signature = ['learned_forest',model['row_protocol']['feature_recipe'],model_pins[seed],options]
                canonical = json.dumps(signature,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
                pins[group]['scorer_signature'] = hashlib.sha256(canonical).hexdigest()
        inputs.update(method=method,identity_pins=pins,verifier=(ROOT/'collect_native_m1.py').read_text())
    elif method != 'M1':
        bound = json.loads((ROOT/'pair-binding-independent-readback.json').read_bytes())
        by_seed = {r['seed']: r['checkpoint_sha256'] for r in bound}
        inputs.update(method=method, checkpoint_pins=[by_seed[seed] for seed in (1337, 2027, 3407)],
                      verifier=(ROOT/'collect_native_m1.py').read_text())

    if method == 'M4':
        helpers = {
            'audit_native_m4_birth_scores.py': ROOT/'audit_native_m4_birth_scores.py',
            'tools/event_track_v2x/audit_mechanism_replay_v2.py':
                ROOT.parents[3]/'tools/event_track_v2x/audit_mechanism_replay_v2.py',
        }
        inputs['birth_audit_sources'] = {name: path.read_text() for name, path in helpers.items()}
        for name, text in inputs['birth_audit_sources'].items():
            compile(text, name, 'exec')

    source = (ROOT / 'native_m1_readback_worker.py').read_text()
    program = source.replace('__CASES__', repr(groups)).replace('__INPUTS__', repr(inputs))
    compile(program, 'native_m1_readback_worker.py', 'exec')
    task = register_derived_task(client, client.get_task(PARENT),
                                 f'V2V {method} independent replay and fixed GT geometry ' + ' '.join(map(str, groups)),
                                 'native_m1_readback_worker.py', program)
    require_batch(task)
    if task['status'] == 'created':
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
    row = dict(task=task['id'], groups=groups)
    with records.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(records.read_bytes()) if records.exists() else []
        if row not in current:
            current.append(row)
            pending = records.with_suffix('.partial')
            pending.write_text(json.dumps(current, indent=2))
            pending.replace(records)
    print(row, flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', type=int, choices=range(9))
    parser.add_argument('--existing-asset', help='Use an already registered ClearML asset after verifying its bytes')
    parser.add_argument('--method', choices=('M0', 'M1', 'M2', 'M3', 'M4', 'learned-ci', 'geometry', *IDENTITY_METHODS), default='M1')
    args = parser.parse_args()
    main(args.groups, args.existing_asset, args.method)
