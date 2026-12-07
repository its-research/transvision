"""Stage or dispatch train-only V2V restricted-support teacher replays."""
import argparse
import hashlib
from inspect import getsource
import json

from collect_native_clearml import CoverageReader
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT
from dispatch_native_resource_measurement import artifacts
from prepare_control_census import register_derived_task
from quartet_resources import resources
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

PLAN = ROOT / 'native-restricted-teacher-input-plan.json'
REGISTRY = ROOT / 'native-restricted-teacher-dispatch.json'
BATCHES = ((0, 1, 2, 3), (4, 5, 6, 7, 8))
MODEL_PATH = 'transvision/models/event_track_v2x'
WITNESS_PATHS = tuple(f'{MODEL_PATH}/{name}.py' for name in (
    'exclusive_teacher_probe_witness', 'recovery_off_paper_runtime', 'recovery_off_teacher_probe_witness',
    'allocation_training')) + ('tools/event_track_v2x/run_paper.py',)


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def witness_configuration(row):
    return dict(row['teacher_configuration'], teacher_probe_witness='restricted_raw_v1')


def parallel_entry_source(source):
    marker = "    run.add_argument('--cpu-resource', action='store_true')"
    if source.count(marker) != 1:
        raise ValueError('teacher replay CLI structure differs')
    source = source.replace(marker,marker+
        "\n    run.add_argument('--teacher-sequence-processes',type=int,default=0)")
    first = source.index('    with ci_reference as counts:')
    last = source.index('    if counts is not None:',first)
    serial = ''.join('    '+line for line in source[first:last].splitlines(keepends=True))
    candidate = """    if a.teacher_sequence_processes:
        if (not a.cpu_resource or not a.v2v_ci_reference or policy is not None
                or configuration.get('allocation')!='teacher'):
            raise ValueError('parallel teacher requires the pinned CPU teacher replay')
        from run_native_teacher_parallel import parallel_replay
        result, rows = parallel_replay(cache, events, a.output, workers=a.teacher_sequence_processes,
                         configuration=configuration, protocol=protocol, model_binding=binding,
                         scorer=scorer, reference=(Path(a.v2v_ci_reference),a.v2v_ci_reference_sha256),
                         fixture=a.fixture)
        counts = {key:sum(row['ci'][key] for row in rows.values()) for key in ('calls','fallbacks')}
    else:
"""
    return source[:first]+candidate+serial+source[last:]


def worker_overrides(sequence_processes):
    overrides = {path:(ROOT.parents[3]/path).read_text() for path in WITNESS_PATHS}
    if sequence_processes:
        entry = 'tools/event_track_v2x/run_paper.py'
        overrides[entry] = parallel_entry_source(overrides[entry])
        for name in ('run_native_teacher_parallel.py','assemble_native_sequence_replay.py'):
            overrides['tools/event_track_v2x/'+name] = (ROOT/name).read_text()
    return overrides


WORKER = r"""
from concurrent.futures import ThreadPoolExecutor


def extract(asset, destination, prefixes=None):
    destination.mkdir()
    with tarfile.open(download(asset), 'r|gz') as archive:
        for member in archive:
            if prefixes is None or member.name.split('/', 1)[0] in prefixes:
                archive.extract(member, destination, filter='data')


def checked(root, spec):
    path = (root / spec['path']).resolve(strict=True)
    if not path.is_relative_to(root) or sha(path) != spec['sha256']:
        raise ValueError(f"teacher input differs: {spec['path']}")
    return path


def bound(name, path):
    return ['--' + name, str(path), '--' + name + '-sha256', sha(path)]


def run(group, root, sequence_processes):
    row = INPUT['groups'][group]
    inputs, code = root/'inputs', root/'code'
    seed = row['seed']
    cache = root/'cache'/f'cache-{seed}'
    assert sha(cache/'manifest.json') == row['cache_manifest_sha256']
    schedule = checked(inputs, row['schedule'])
    checkpoint = checked(root/'models', row['checkpoint'])
    if checkpoint.name != 'checkpoint.json':
        raise ValueError('teacher checkpoint binding must name checkpoint.json')
    ci = checked(code, INPUT['runtime_ci_source'])
    folder = root / f'case-{group}'
    folder.mkdir()
    portable = json.loads(checked(inputs, row['nominal_admission']).read_bytes())
    nominal = folder/'nominal-admission.json'
    local = {role: dict(path=str(checked(inputs, spec)), sha256=spec['sha256'])
             for role, spec in portable.items()}
    nominal.write_bytes(canonical(local))
    config = folder/'configuration.json'
    assert hashlib.sha256(canonical(row['teacher_configuration'])).hexdigest() == row['teacher_configuration_sha256']
    config.write_bytes(canonical(witness_configuration(row)))
    output = folder/'replay'
    command = [sys.executable, str(code/'tools/event_track_v2x/run_paper.py'), 'replay',
        '--dataset', 'v2v4real', '--split', 'train', '--output', str(output),
        '--device', 'cpu', '--cpu-resource', '--evaluation-protocol', 'v2v4real-official-benchmark-vehicle-v1',
        '--cache', str(cache), '--cache-sha256', row['cache_manifest_sha256'],
        *bound('schedule', schedule), *bound('configuration', config),
        '--checkpoint', str(checkpoint.parent), '--checkpoint-sha256', row['checkpoint']['sha256'],
        *bound('nominal-admission', nominal), *bound('v2v-ci-reference', ci)]
    if sequence_processes:
        command.extend(('--teacher-sequence-processes',str(sequence_processes)))
    with subprocess.Popen(command, cwd=code, env=dict(os.environ, **CPU_ENV)) as child:
        print('RESTRICTED_TEACHER_REPLAY_STARTED', group, seed, row['delay_us'], child.pid, row['events'], flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)
    replay = json.loads((output/'receipt.json').read_bytes())
    plan = json.loads((output/'plan.json').read_bytes())
    assert replay['status'] == 'software_replay_completed' and replay['fixture'] is False
    assert replay['completed_events'] == plan['expected_events'] == row['events']
    assert replay['completed_sequences'] == plan['expected_sequences'] == row['sequences']
    assert plan['protocol']['split'] == 'train' and plan['configuration'] == witness_configuration(row)
    assert plan['model_binding']['checkpoint_sha256'] == row['checkpoint']['sha256']
    assert plan['model_binding']['v2v_ci_reference_sha256'] == INPUT['runtime_ci_source']['sha256']
    members = dict(replay['files'])
    members.update((d['path'], d['sha256']) for d in replay['databases'].values())
    members['receipt.json'] = sha(output/'receipt.json')
    archive = folder/'restricted-teacher.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=2) as stream:
        for name, pin in sorted(members.items()):
            stream.add(checked(output, dict(path=name, sha256=pin)), arcname=name, recursive=False)
    print('RESTRICTED_TEACHER_REPLAY_COMPLETE', group, row['events'], row['events'], flush=True)
    return group, archive, dict(group=group, seed=seed, delay_us=row['delay_us'], events=row['events'],
        input_plan_sha256=INPUT['input_plan_sha256'], replay_receipt_sha256=members['receipt.json'],
        witness_mode='restricted_raw_v1',
        evidence_sha256=sha(archive), evidence_bytes=archive.stat().st_size,
        formal_teacher_acceptance=False, priority_training_ready=False)


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES)) >= 2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V native restricted-support teachers', auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-restricted-teacher-', dir='/clearml_agent_cache') as temp:
        root = Path(temp)
        for role in ('code', 'inputs', 'models'):
            extract(INPUT['assets']['data' if role == 'inputs' else role], root/role)
        for path, text in OVERRIDES.items():
            (root/'code'/path).write_text(text)
        cache_names = {f"cache-{INPUT['groups'][i]['seed']}" for i in CASES}
        extract(INPUT['assets']['cache'], root/'cache', cache_names)
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography==46.0.3'], check=True)
        print('RESTRICTED_TEACHER_INPUTS_VERIFIED', CASES, flush=True)
        sequence_processes = 0
        if REQUESTED_SEQUENCE_PROCESSES:
            cpus, memory = resources()
            sequence_processes = min(REQUESTED_SEQUENCE_PROCESSES,cpus//min(4,len(CASES)))
            if sequence_processes < 2:
                raise ValueError('insufficient container CPU capacity for sequence-parallel teacher replay')
            print('RESTRICTED_TEACHER_SEQUENCE_RESOURCES',cpus,memory,sequence_processes,flush=True)
        failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(run,i,root,sequence_processes):i for i in CASES}
            for future in as_completed(jobs):
                group = jobs[future]
                try:
                    _, archive, receipt = future.result()
                    assert task.upload_artifact(f'restricted-teacher-{group}', archive, wait_on_upload=True)
                    path = archive.with_name('restricted-teacher-receipt.json')
                    path.write_bytes(canonical(dict(receipt, task=task.id)))
                    assert task.upload_artifact(f'restricted-teacher-receipt-{group}', path, wait_on_upload=True)
                    print('RESTRICTED_TEACHER_ARCHIVED', group, flush=True)
                except Exception as exc:
                    failures.append(group)
                    print('RESTRICTED_TEACHER_FAILED', group, repr(exc), flush=True)
        if failures:
            raise RuntimeError(f'failed restricted teacher replays: {failures}')
    task.close()
"""


def program(plan, plan_sha256, groups, overrides, *, sequence_processes=0):
    chosen = list(groups)
    assert tuple(chosen) in BATCHES and len(plan['groups']) == 9
    inputs = dict(input_plan_sha256=plan_sha256, assets=plan['assets'],
                  groups={i: plan['groups'][i] for i in chosen}, runtime_ci_source=plan['runtime_ci_source'])
    cpu_env = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE'), '1')
    cpu_env.update(CUDA_VISIBLE_DEVICES='', PYTHONHASHSEED='0')
    preamble = PREAMBLE.replace('[1337, 2027, 3407]', repr(chosen))
    source = preamble.replace('__INPUT__', repr(inputs)).replace('__OVERRIDES__', repr(overrides))
    source += f'\nCPU_ENV = {cpu_env!r}\nREQUESTED_SEQUENCE_PROCESSES = {sequence_processes!r}\n\n'
    source += '\n'.join(getsource(fn) for fn in (canonical,witness_configuration,resources)) + WORKER
    compile(source, 'native_restricted_teacher_worker.py', 'exec')
    require_batch(dict(name='V2V native restricted-support teachers', script=dict(diff=source)))
    return source


def main(register, enqueue, replace_failed=None, *, sequence_processes=0):
    plan = json.loads(PLAN.read_bytes())
    client = CoverageReader()
    binding = artifacts(client)
    assert all(binding[role] == spec for role, spec in plan['assets'].items())
    overrides = worker_overrides(sequence_processes)
    for path, source in overrides.items():
        compile(source, path, 'exec')
    witness_sources = {path: hashlib.sha256(text.encode()).hexdigest() for path, text in overrides.items()}
    current = json.loads(REGISTRY.read_bytes()) if REGISTRY.exists() else []
    previous = None
    if replace_failed:
        previous, = [row for row in current if row['task'] == replace_failed]
        task = client._api('tasks.get_by_id',{'task':replace_failed})['task']
        if task['status'] != 'failed' or task.get('execution',{}).get('artifacts'):
            raise ValueError('teacher replacement requires a failed task with no registered outputs')
    elif current and (register or enqueue):
        raise ValueError('teacher batches already registered; use --replace-failed for a corrected batch')
    registry = []
    for groups in BATCHES:
        if previous and list(groups) != previous['groups']:
            registry.append(next(row for row in current if row['groups'] == list(groups)))
            continue
        source = program(plan,digest(PLAN),groups,overrides,sequence_processes=sequence_processes)
        sha = hashlib.sha256(source.encode()).hexdigest()
        row = dict(groups=list(groups), script_sha256=sha, witness_source_sha256=witness_sources)
        if register or enqueue:
            task = register_derived_task(client, client.get_task(PARENT),
                'V2V native restricted-support teachers ' + sha[:12],
                'native_restricted_teacher_worker.py', source)
            row.update(task=task['id'], status=task['status'])
            if previous:
                row['previous_attempts'] = [*previous.get('previous_attempts',[]),previous['task']]
            if enqueue and task['status'] == 'created' and (queue := idle_queue(client)):
                client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
                row.update(status=client.get_task(task['id'])['status'], queue=queue['name'])
                enqueue = False
        registry.append(row)
        print(row, flush=True)
    if register or registry[0].get('task'):
        temporary = REGISTRY.with_suffix('.partial')
        temporary.write_text(json.dumps(registry, indent=2) + '\n')
        temporary.replace(REGISTRY)


def enqueue_registered(client, queue):
    """Release one existing teacher batch on the eligible queue."""
    if not REGISTRY.exists():
        return None
    rows = json.loads(REGISTRY.read_bytes())
    for row in rows:
        task = client.get_task(row['task'])
        if task['status'] != 'created':
            continue
        assert task['parent'] == PARENT
        assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == row['script_sha256']
        require_batch(task)
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
        row.update(status=client.get_task(task['id'])['status'], queue=queue['name'])
        temporary = REGISTRY.with_suffix('.partial')
        temporary.write_text(json.dumps(rows, indent=2) + '\n')
        temporary.replace(REGISTRY)
        return row
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--enqueue', action='store_true')
    parser.add_argument('--replace-failed')
    parser.add_argument('--sequence-processes',type=int,choices=(0,*range(2,9)),default=0)
    args = parser.parse_args()
    main(args.register or bool(args.replace_failed),args.enqueue,args.replace_failed,
         sequence_processes=args.sequence_processes)
