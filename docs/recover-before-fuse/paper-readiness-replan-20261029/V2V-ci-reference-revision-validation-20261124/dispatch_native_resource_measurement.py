"""Compile or dispatch a serial, full-delay V2V train resource measurement."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import tarfile

from collect_native_clearml import CoverageReader, metadata_for
from collect_native_m1 import download_verified
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT, asset
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest

REPORT = 'resource-measurement-result'

WORKER = r"""
import platform


def extract(record, directory, prefixes=None):
    directory.mkdir()
    with tarfile.open(download(record), 'r|gz') as bundle:
        for member in bundle:
            if prefixes is None or member.name.split('/', 1)[0] in prefixes:
                bundle.extract(member, directory, filter='data')


def flags(name, path):
    return ['--' + name, str(path), '--' + name + '-sha256', sha(path)]


def publish(task, root, prepared, result, run, report_files):
    plan = prepared/'plan/plan.json'
    receipt = run/'receipt.json'
    summary = result/'receipt.json'
    runs = json.loads(receipt.read_bytes())
    aggregate = json.loads(summary.read_bytes())
    assert runs['status'] == 'completed' and runs['plan_sha256'] == sha(plan)
    assert aggregate['plan_sha256'] == sha(plan) and aggregate['receipt_sha256'] == sha(receipt)
    assert len(runs['jobs']) == 396 and len(aggregate['candidates']) == 44
    assert all(len(row['trials']) == 9 for row in aggregate['candidates'])
    archive = root/'resource-evidence.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
        for name, path in report_files.items():
            tar.add(path, arcname=name, recursive=False)
        for trial in runs['jobs']:
            for name, pin in trial['files'].items():
                source = run/trial['id']/name
                assert sha(source) == pin
                tar.add(source, arcname=f"run/{trial['id']}/{name}", recursive=False)
    assert task.upload_artifact('resource-measurement-evidence', archive, wait_on_upload=True)
    result_receipt = root/'measurement-result.json'
    result_receipt.write_text(json.dumps(dict(
        kind='native_v2v_train_resource_remote_receipt_v1', task=task.id, worker=EXPECTED_WORKER,
        delay_us=DELAY, trials=len(runs['jobs']), candidates=len(aggregate['candidates']), inputs=INPUT,
        plan_sha256=sha(plan), run_receipt_sha256=sha(receipt), summary_sha256=sha(summary),
        evidence_sha256=sha(archive), evidence_bytes=archive.stat().st_size,
        exclusive_worker_independently_verified=False), indent=2))
    assert task.upload_artifact('resource-measurement-result', result_receipt, wait_on_upload=True)


if __name__ == '__main__':
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V full-delay train CPU resource measurement',
                     auto_connect_frameworks=False)
    assert os.environ['CLEARML_WORKER_ID'] == EXPECTED_WORKER
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    with TemporaryDirectory(prefix='v2v-train-resource-', dir='/clearml_agent_cache') as temp:
        root = Path(temp)
        code, inputs, models, cache, evaluator = (root/n for n in ('code','inputs','models','cache','evaluator'))
        extract(INPUT['code'], code)
        extract(INPUT['evaluator'], evaluator)
        print('RESOURCE_WORKER_STEP 1 4 offline_evaluator_start', flush=True)
        evaluated = root/'qualified-evaluator'
        subprocess.run(['/bin/sh', str(evaluator/'qualify.sh'), str(evaluated)], check=True)
        verification = json.loads((evaluated/'receipt.json').read_bytes())
        assert verification['reference_original_bytes_checked']
        assert verification['python'] == '3.10.19'

        cpu_env = dict(os.environ, **CPU_THREADS)
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography==46.0.3'], check=True)
        runtime = root/'mht-runtime.json'
        runtime.write_text(MHT_RUNTIME)
        verifier = root/'verify_native_mht_runtime.py'
        verifier.write_text(MHT_VERIFIER)
        observed = subprocess.check_output([sys.executable, str(verifier), str(runtime), sha(runtime)], env=cpu_env)
        lock = root/'environment-lock.json'
        lock.write_text(json.dumps(dict(mht=json.loads(observed), evaluator=verification), sort_keys=True))
        print('RESOURCE_WORKER_STEP 2 4 target_runtimes_verified', flush=True)

        extract(INPUT['data'], inputs)
        extract(INPUT['models'], models)
        extract(INPUT['cache'], cache, {'cache-1337', 'cache-2027', 'cache-3407'})
        input_receipt = root/'input-package.json'
        input_receipt.write_text(DATA_RECEIPT)
        prepared = root/'prepared'
        subprocess.run([sys.executable, str(code/'plan_native_resource_measurement.py'),
            '--inputs', str(inputs), '--cache-root', str(cache), '--model-root', str(models),
            '--delay', str(DELAY), '--output', str(prepared),
            *flags('input-package', input_receipt), *flags('environment-lock', lock),
            *flags('ci-reference', code/'v2v-ci-source.py')], cwd=code, env=cpu_env, check=True)
        plan = prepared/'plan/plan.json'
        assert len(json.loads(plan.read_bytes())['jobs']) == 396
        print('RESOURCE_WORKER_STEP 3 4 trials_start', flush=True)
        run, result = root/'run', root/'summary'
        scanner = code/'tools/event_track_v2x/scan_paper_resources.py'
        independent = evaluated/'venv/bin/python'
        subprocess.run([sys.executable, str(scanner), 'run', *flags('plan', plan),
            '--output', str(run), '--python', sys.executable, '--evaluator-python', str(independent),
            '--timeout', str(TRIAL_TIMEOUT)], cwd=code, env=cpu_env, check=True)
        subprocess.run([sys.executable, str(scanner), 'summarize', *flags('plan', plan),
            '--run', str(run), '--receipt-sha256', sha(run/'receipt.json'),
            '--output', str(result)], cwd=code, env=cpu_env, check=True)
        plan_doc = json.loads(plan.read_bytes())
        schedule_files = {f'schedules/{seed}.jsonl': Path(data['schedule']['path'])
                          for seed, data in plan_doc['seed_inputs'].items()}
        publish(task, root, prepared, result, run, {
            'plan.json': plan, 'run/receipt.json': run/'receipt.json',
            'run/runtime.json': run/'runtime.json', 'summary/receipt.json': result/'receipt.json',
            'environment-lock.json': lock, **schedule_files})
        print('RESOURCE_WORKER_STEP 4 4 evidence_archived', flush=True)
    task.close()
"""


def artifacts(client):
    bindings = {}
    for name, role in (('code','measurement-code'), ('evaluator','linux-evaluator'),
                       ('data','train-input'), ('models','train-model')):
        local = json.loads((ROOT/f'native-resource-{role}-package.json').read_bytes())
        upload_role = 'measurement-code-cpu' if name == 'code' else role
        upload = json.loads((ROOT/f'native-resource-{upload_role}-upload.json').read_bytes())
        task = client.get_task(upload['task'])
        assert task['status'] == 'completed'
        bindings[name] = asset(task, upload['artifact'])
        assert (bindings[name]['sha256'], bindings[name]['bytes']) == (local['archive_sha256'], local['archive_bytes'])
    data = json.loads((ROOT/'native-resource-train-input-package.json').read_bytes())
    bindings['cache'] = data['reused_train_cache_source']['asset']
    cache = client.get_task(bindings['cache']['task'])
    assert cache['status'] == 'completed' and asset(cache, bindings['cache']['key']) == bindings['cache']
    return bindings


def program(bindings, worker, delay, timeout):
    contract = (ROOT/'native-mht-linux-runtime-readback.json').read_text()
    cpu_threads = dict(json.loads(contract)['required_thread_environment'], CUDA_VISIBLE_DEVICES='')
    declarations = dict(INPUT=bindings, EXPECTED_WORKER=worker, DELAY=delay, TRIAL_TIMEOUT=timeout,
        CPU_THREADS=cpu_threads,
        DATA_RECEIPT=(ROOT/'native-resource-train-input-package.json').read_text(),
        MHT_RUNTIME=contract,
        MHT_VERIFIER=(ROOT/'verify_native_mht_runtime.py').read_text())
    source = PREAMBLE.split('CASES =', 1)[0] + PREAMBLE[PREAMBLE.index('def sha('):]
    source += '\n' + '\n'.join(f'{name} = {value!r}' for name, value in declarations.items()) + '\n' + WORKER
    compile(source, 'v2v_native_resource_measurement_worker.py', 'exec')
    return source


def eligible_queue(client, worker):
    queue = idle_queue(client)
    if not queue:
        return None
    workers = client._api('workers.get_all', {'last_seen': 180})['workers']
    host = worker.split(':gpu', 1)[0]
    if any(w.get('task') and w['id'].split(':gpu', 1)[0] == host for w in workers):
        return None
    listeners = {w['id'] for w in workers if not w.get('task') and any(q['id'] == queue['id'] for q in w['queues'])}
    return queue if listeners == {worker} else None


def verify_trial(job, trial, bound, records, plan, timing, event_pin, cpu, delay):
    data = plan['seed_inputs'][str(job['seed'])]
    assert trial['seed_inputs'] == data
    replay = records['replay/receipt.json']
    replay_plan = records['replay/plan.json']
    costs = records['replay/resources.json']
    evaluation = records['evaluation/report.json']
    pins = trial['files']
    assert replay['status'] == 'software_replay_completed' and replay['fixture'] is False
    assert replay['completed_events'] == bound['event_count'] == len(timing) == 7105
    assert replay['files']['timings.json'] == pins['replay/timings.json']
    assert replay['files']['predictions.jsonl'] == pins['replay/predictions.jsonl']
    assert records['configuration.json'] == replay_plan['configuration'] == job['configuration']
    assert replay_plan['events_sha256'] == event_pin
    assert replay_plan['cache_sha256'] == data['cache_manifest']['sha256']
    model = replay_plan['model_binding']
    assert model['nominal_schedule_binding']['admission_sha256'] == data['nominal_admission']['sha256']
    assert model['nominal_schedule_binding']['schedule']['remote_delay_us'] == delay
    assert model['v2v_ci_reference_sha256'] == plan['v2v_ci_reference']['sha256']
    assert model['CPU_resource_runtime'] == cpu
    if job['checkpoint'] is not None:
        assert model['seed'] == job['seed'] and model['checkpoint_sha256'] == job['checkpoint']['sha256']
    assert evaluation['status'] == 'evaluated' and evaluation['fixture'] is False
    assert evaluation['protocol'] == plan['protocol']
    assert evaluation['metrics'][plan['objective']] == bound['score']
    linked = evaluation['input_sha256']
    assert linked[data['gt_manifest']['path']] == data['gt_manifest']['sha256']
    for name in ('replay/receipt.json', 'replay/predictions.jsonl'):
        suffix = f"/run/{job['id']}/{name}"
        assert [pin for path,pin in linked.items() if path.endswith(suffix)] == [pins[name]]
    assert [row['event'] for row in timing] == list(range(len(timing)))
    seconds = sorted(row['seconds'] for row in timing)
    assert all(type(n) in (int,float) and math.isfinite(n) and n >= 0 for n in seconds)
    duration = math.fsum(seconds)
    wall = trial['process_wall_seconds']
    assert set(wall) == {'replay', 'evaluation'} and all(math.isfinite(s) and s > 0 for s in wall.values())
    assert 0 < duration <= wall['replay'] + 1e-9

    def quantile(probability):
        index = (len(seconds)-1)*probability
        lower, upper = math.floor(index), math.ceil(index)
        return seconds[lower] + (index-lower)*(seconds[upper]-seconds[lower])

    measures = dict(**costs['costs'], peak_rss_bytes=replay['peak_rss_native_units']*1024,
        state_file_bytes=sum(d['file_bytes'] for d in costs['databases'].values()),
        p50_seconds=quantile(.5), p95_seconds=quantile(.95), p99_seconds=quantile(.99),
        maximum_seconds=seconds[-1], events_per_replay_second=len(seconds)/wall['replay'],
        events_per_stream_second=len(seconds)/duration, replay_process_seconds=wall['replay'])
    assert bound['database_inventory'] == costs['databases']
    assert measures.keys() == bound['measured'].keys()
    assert all(math.isfinite(x) and x >= 0 and math.isclose(x, bound['measured'][name], rel_tol=1e-12, abs_tol=1e-12)
               for name,x in measures.items()), job['id']


def verify_evidence(archive_path, report):
    with tarfile.open(archive_path, 'r|gz') as archive:
        def member_bytes(name, pin):
            member = archive.next()
            assert member and member.name == name and member.isfile(), name
            raw = archive.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == pin, name
            return raw

        plan = json.loads(member_bytes('plan.json', report['plan_sha256']))
        receipt = json.loads(member_bytes('run/receipt.json', report['run_receipt_sha256']))
        runtime = json.loads(member_bytes('run/runtime.json', receipt['runtime_sha256']))
        summary = json.loads(member_bytes('summary/receipt.json', report['summary_sha256']))
        lock = json.loads(member_bytes('environment-lock.json', plan['environment_lock']['sha256']))
        event_pins = {}
        for seed, data in plan['seed_inputs'].items():
            raw = member_bytes(f'schedules/{seed}.jsonl', data['schedule']['sha256'])
            events = [json.loads(line) for line in raw.splitlines() if line.strip()]
            assert len(events) == 7105
            canonical = json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            event_pins[seed] = hashlib.sha256(canonical).hexdigest()
        assert plan['protocol']['split'] == 'train' and plan['measurement_only'] and not plan['fixture']
        assert receipt['status'] == 'completed' and receipt['plan_sha256'] == report['plan_sha256']
        assert summary['plan_sha256'] == report['plan_sha256'] and summary['receipt_sha256'] == report['run_receipt_sha256']
        assert summary['status'] == 'measurements_read_back' and not summary['fixture']
        cpu = summary['actual_CPU_runtime']
        assert runtime['system'] == 'Linux' and runtime['machine'] == cpu['machine'] == 'x86_64'
        assert runtime['device'] == cpu['device'] == 'cpu'
        assert cpu['torch_threads'] == cpu['torch_interop_threads'] == 1
        assert all(cpu[name] == value for name, value in lock['mht']['runtime'].items())
        assert runtime['threads']['CUDA_VISIBLE_DEVICES'] == ''
        assert len(plan['jobs']) == len(receipt['jobs']) == report['trials'] == 396
        assert len(summary['candidates']) == report['candidates'] == 44
        candidates = {row['candidate']: {(trial['seed'], trial['repetition']): trial for trial in row['trials']}
                      for row in summary['candidates']}
        coverage = {(seed, repetition) for seed in (1337, 2027, 3407) for repetition in (1, 2, 3)}
        assert len(candidates) == 44 and all(set(rows) == coverage for rows in candidates.values())
        expected_files = {'configuration.json', 'replay/receipt.json', 'replay/plan.json',
                          'replay/resources.json', 'replay/predictions.jsonl', 'replay/timings.json',
                          'evaluation/report.json'}
        assert len({job['id'] for job in plan['jobs']}) == 396
        assert {(job['candidate'], job['seed'], job['repetition']) for job in plan['jobs']} == {
            (candidate, seed, repetition) for candidate in candidates for seed, repetition in coverage}
        assert all(math.isclose(row['mean_score'], mean(trial['score'] for trial in row['trials']), abs_tol=1e-12)
                   for row in summary['candidates'])
        for job, trial in zip(plan['jobs'], receipt['jobs'], strict=True):
            assert trial['id'] == job['id']
            bound = candidates[job['candidate']][(job['seed'], job['repetition'])]
            assert bound['event_count'] == 7105 and set(trial['files']) == expected_files
            records = {}
            remaining = dict(trial['files'])
            prefix = f"run/{job['id']}/"
            for _ in expected_files:
                member = archive.next()
                assert member and member.isfile() and member.name.startswith(prefix)
                name = member.name[len(prefix):]
                pin = remaining.pop(name)
                with archive.extractfile(member) as content:
                    if name != 'replay/predictions.jsonl':
                        raw = content.read()
                        records[name] = json.loads(raw)
                        observed = hashlib.sha256(raw).hexdigest()
                    else:
                        observed = hashlib.file_digest(content, 'sha256').hexdigest()
                assert observed == pin, member.name
            verify_trial(job, trial, bound, records, plan, records['replay/timings.json'],
                         event_pins[str(job['seed'])], cpu, report['delay_us'])
        assert archive.next() is None
    return cpu


def readback(registry, output):
    registered = json.loads(registry.read_bytes())
    client = CoverageReader()
    task = client.get_task(registered['task'])
    assert task['status'] == 'completed' and task['last_worker'] == registered['worker']
    assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == registered['program_sha256']
    meta = metadata_for(task, REPORT)
    raw = client.read_artifact(meta)
    assert len(raw) == meta['content_size'] and hashlib.sha256(raw).hexdigest() == meta['hash']
    report = json.loads(raw)
    assert report['task'] == task['id'] and report['worker'] == registered['worker']
    assert report['delay_us'] == registered['delay_us'] and report['inputs'] == registered['inputs']
    payload = metadata_for(task, 'resource-measurement-evidence')
    assert (payload['hash'], payload['content_size']) == (report['evidence_sha256'], report['evidence_bytes'])
    output.mkdir()
    archive = output/'resource-evidence.tar.gz'
    download_verified(client, payload, archive)
    runtime = verify_evidence(archive, report)
    (output/'independent-receipt.json').write_text(json.dumps(dict(
        task=task['id'], delay_us=report['delay_us'], worker=report['worker'], trials=report['trials'],
        candidates=report['candidates'], result_sha256=meta['hash'], evidence_sha256=payload['hash'],
        actual_CPU_runtime=runtime, exclusive_worker_independently_verified=False), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delay', type=int, choices=(0, 100000, 200000))
    parser.add_argument('--worker', help='ClearML ID of the isolated worker')
    parser.add_argument('--trial-timeout', type=int)
    parser.add_argument('--enqueue', action='store_true')
    parser.add_argument('--readback', type=Path, help='registry of a completed measurement task')
    parser.add_argument('--output', type=Path, help='empty destination directory for evidence readback')
    args = parser.parse_args()
    if args.readback:
        if not args.output or args.enqueue or args.delay is not None or args.worker or args.trial_timeout is not None:
            parser.error('readback takes only --readback and --output')
        readback(args.readback, args.output)
        return
    if args.delay is None or not args.trial_timeout or args.trial_timeout <= 0 or (args.enqueue and not args.worker):
        parser.error('positive timeout and explicit worker when dispatching required')
    client = CoverageReader()
    bindings = artifacts(client)
    source = program(bindings, args.worker, args.delay, args.trial_timeout)
    pin = hashlib.sha256(source.encode()).hexdigest()
    if not args.worker:
        print('RESOURCE_MEASUREMENT_WORKER_COMPILED', args.delay, pin, flush=True)
        return
    task = register_derived_task(client, client.get_task(PARENT),
        f'V2V train CPU resource measurements {args.delay} {pin[:12]}',
        'v2v_native_resource_measurement_worker.py', source)
    row = dict(task=task['id'], status=task['status'], delay_us=args.delay, worker=args.worker,
               program_sha256=pin, inputs=bindings)
    if task['status'] == 'created' and args.enqueue and (queue := eligible_queue(client, args.worker)):
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
        row.update(status=client.get_task(task['id'])['status'], queue=queue['name'])
    path = ROOT/f'native-resource-run-{args.delay}-{pin[:12]}.json'
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(row, indent=2)+'\n')
    temp.replace(path)
    print(row, flush=True)


if __name__ == '__main__':
    main()
