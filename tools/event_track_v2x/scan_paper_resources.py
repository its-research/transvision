#!/usr/bin/env python3
"""Train-only resource scan: immutable plan, fresh-process runs, constrained
freeze.

No GPU jobs or evaluator runs are launched by planning. Run is explicit. Frozen choices are software receipts, not certificates of official/full dataset coverage.
"""
import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file  # noqa: E402
from transvision.models.event_track_v2x.experiment_progress import ExperimentProgress  # noqa: E402
from transvision.models.event_track_v2x.paper_cpu_resources import CPU_ENV  # noqa: E402
from transvision.models.event_track_v2x.paper_protocol import PAPER, SEEDS, PaperProtocol  # noqa: E402


def write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value))


def checked(binding):
    if set(binding) != {'path', 'sha256'}:
        raise ValueError('explicit path and sha256 required')
    path = Path(binding['path'])
    if not path.is_absolute() or not path.is_file() or sha_file(path) != binding['sha256']:
        raise ValueError('missing or changed asset: ' + str(path))
    return path


def fresh_directory(path):
    path = Path(path).absolute()
    if path.exists() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('new directory without symlink ancestors required')
    path.mkdir()
    return path


def run_stage_with_eta(argv, env, stdout_path, stderr_path, timeout, *, job_id, stage):
    """Keep complete child logs on disk; forward only bounded progress fields."""
    allowed_stages = {'paper_replay_events', 'independent_evaluation_aggregate',
                      'independent_evaluation_sequences'}

    def forward(line):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(row, dict) or row.get('kind') != 'rbf_experiment_progress_v1' or row.get('stage') not in allowed_stages:
            return
        if (type(row.get('completed')) is not int or type(row.get('total')) is not int
                or row['total'] <= 0 or not 0 <= row['completed'] <= row['total']):
            return
        eta = row.get('eta_seconds')
        if eta is not None and (type(eta) not in (int, float) or not math.isfinite(eta) or eta < 0):
            return
        finish = None
        if eta is not None:
            try:
                finish = (datetime.datetime.now(datetime.timezone.utc)
                          + datetime.timedelta(seconds=eta)).isoformat()
            except OverflowError:
                pass
        print(json.dumps(dict(kind='rbf_child_experiment_progress_v1', job_id=job_id,
                              subprocess_stage=stage, stage=row['stage'], completed=row['completed'],
                              total=row['total'], eta_seconds=eta, estimated_finish_utc=finish,
                              eta_status='warming_up' if eta is None else 'estimated',
                              experiment_acceptance_proven=False), sort_keys=True), flush=True)

    with Path(stdout_path).open('xb') as stdout, Path(stderr_path).open('xb') as stderr:
        process = subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr)
        deadline = time.monotonic() + timeout
        pending = b''
        with Path(stdout_path).open('rb', buffering=0) as reader:
            while True:
                chunk = reader.read(65536)
                if chunk:
                    pending += chunk
                    lines = pending.split(b'\n')
                    pending = lines.pop()
                    for line in lines:
                        forward(line)
                    if len(pending) > 1048576:
                        pending = b''
                    continue
                if process.poll() is not None:
                    if pending:
                        forward(pending)
                    return process.returncode
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.kill()
                    process.wait()
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    process.wait(timeout=min(1., remaining))
                except subprocess.TimeoutExpired:
                    pass


DATA_INPUTS = ('cache_manifest', 'schedule', 'gt_manifest')


def input_sets(plan):
    if 'seed_inputs' not in plan:
        keys = DATA_INPUTS
        if 'nominal_admission' in plan:
            if plan['protocol']['dataset'] != 'v2v4real':
                raise ValueError('nominal admission is only supported for V2V')
            keys += ('nominal_admission',)
        return {str(seed): {key: plan[key] for key in keys} for seed in SEEDS}
    inputs = plan['seed_inputs']
    if set(inputs) != {str(seed) for seed in SEEDS} or any(key in plan for key in (*DATA_INPUTS,'nominal_admission')):
        raise ValueError('explicit seed inputs for all three seeds without shared inputs required')
    keys = set(DATA_INPUTS)
    if plan['protocol']['dataset'] == 'v2v4real':
        keys.add('nominal_admission')
    if any(set(row) != keys for row in inputs.values()):
        raise ValueError('complete cache, schedule, GT and applicable nominal admission required for each seed')
    return inputs


def bindings(plan):
    values = [plan['environment_lock']]
    if 'GPU_runtime' in plan:
        values.append(plan['GPU_runtime'])
    if 'v2v_ci_reference' in plan:
        if plan['protocol']['dataset'] != 'v2v4real':
            raise ValueError('CI reference is only supported for V2V')
        values.append(plan['v2v_ci_reference'])
    sets = input_sets(plan)
    for inputs in (sets.values() if 'seed_inputs' in plan else [sets[str(SEEDS[0])]]):
        values.extend(inputs.values())
    return values


def gpu_contract(plan):
    if 'GPU_runtime' not in plan:
        return None
    from transvision.models.event_track_v2x.paper_gpu_resources import validate_contract
    return validate_contract(json.loads(checked(plan['GPU_runtime']).read_bytes()))


def source_files(gpu=False):
    result = list((ROOT / 'transvision/models/event_track_v2x').glob('*.py')) + [
        ROOT / 'tools/event_track_v2x/persistent_mht_tracking.py', ROOT / 'tools/event_track_v2x/run_paper.py', ROOT / 'tools/event_track_v2x/evaluate_paper.py']
    if gpu:
        result.append(ROOT / 'tools/event_track_v2x/rbf_gpu_replay_measurement.py')
    return result


def trial_files(gpu=False, measurement_only=False):
    result = {'configuration.json', 'replay/receipt.json', 'replay/plan.json', 'replay/resources.json', 'replay/predictions.jsonl', 'evaluation/report.json'}
    if measurement_only:
        result.add('replay/timings.json')
    if gpu:
        from transvision.models.event_track_v2x.paper_gpu_resources import trial_files as gpu_files
        result |= gpu_files()
    return result


def validate_plan_source(plan):
    if plan.get('measurement_only'):
        expected = 'rbf_resource_measurement_plan_v1'
    elif 'seed_inputs' in plan:
        expected = 'rbf_resource_scan_plan_v3_seed_bound'
    else:
        expected = 'rbf_resource_scan_plan_v2_GPU' if 'GPU_runtime' in plan else 'rbf_resource_scan_plan_v1'
    if plan['kind'] != expected or plan['source_sha256'] != sha_file(__file__):
        raise ValueError('unknown or stale source plan')
    if 'GPU_runtime' in plan:
        current = {str(p): sha_file(p) for p in source_files(True)}
        if plan['GPU_source_sha256'] != current:
            raise ValueError('GPU runtime sources changed after scan plan')


def plan_scan(spec, output):
    protocol = PaperProtocol(**spec['protocol'])
    protocol.require_train()
    if protocol.candidates != PAPER or type(spec['fixture']) is not bool:
        raise ValueError('explicit main-protocol fixture status required')
    if tuple(spec['seeds']) != SEEDS:
        raise ValueError('freeze requires exactly the three declared seeds')
    repetitions = spec.get('repetitions_per_seed',1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('positive integer repetitions per seed required')
    for asset in bindings(spec):
        checked(asset)
    gpu = gpu_contract(spec)
    for inputs in input_sets(spec).values():
        cache = json.loads(checked(inputs['cache_manifest']).read_bytes())
        gt = json.loads(checked(inputs['gt_manifest']).read_bytes())
        if cache['split'] != 'train' or gt['protocol'] != spec['protocol'] or gt['fixture'] != spec['fixture']:
            raise ValueError('cache/GT selection split or fixture differs')
        if cache.get('fixture', False) and not spec['fixture']:
            raise ValueError('fixture cache cannot support a real scan')
    objective = spec['objective']
    if objective not in ('HOTA', 'IDF1', 'AMOTA', 'AMOTP'):
        raise ValueError('unsupported predeclared objective')
    measurement_only = spec.get('measurement_only', False)
    if type(measurement_only) is not bool:
        raise ValueError('explicit boolean measurement_only mode required')
    limits = spec.get('constraints', {})
    if not isinstance(limits, dict):
        raise ValueError('resource constraints must be a metric-to-limit mapping')
    allowed = {'peak_rss_bytes', 'state_file_bytes', 'p95_seconds', 'model_forward_calls', 'posterior_search_steps', 'action_search_steps', 'assignment_solves'}
    if gpu is not None:
        allowed |= {'peak_device_tensor_bytes', 'peak_device_reserved_bytes', 'replay_wall_seconds', 'replay_process_seconds'}
    if measurement_only:
        if limits or repetitions < 3:
            raise ValueError('measurement-only requires at least three repetitions per seed and no constraints')
        if protocol.dataset=='v2v4real' and 'seed_inputs' not in spec:
            raise ValueError('V2V measurement requires separate inputs for each seed')
    elif not limits or not set(limits) <= allowed or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError('positive predeclared resource constraints required')
    jobs, seen = [], set()
    for candidate in spec['candidates']:
        name = candidate['name']
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in name) or name in seen:
            raise ValueError('unique safe candidate names required')
        seen.add(name)
        configuration = json.loads(checked(candidate['configuration']).read_bytes())
        if configuration['state']['candidate_protocol'] != PAPER or configuration['allocation'] == 'teacher':
            raise ValueError('main protocol inference configuration required')
        # Explicit candidate configs materialize the frozen resource grid. Do not
        # change teacher-trained allocation bindings by silently editing limits.
        for seed in SEEDS:
            identity = None if configuration['method'] == 'geometry' else candidate['checkpoints'][str(seed)]
            priority = candidate.get('priorities', {}).get(str(seed))
            if identity is not None:
                checkpoint_path = checked(identity)
                if checkpoint_path.name != 'checkpoint.json' or json.loads(checkpoint_path.read_bytes())['seed'] != seed:
                    raise ValueError('identity checkpoint manifest/seed differs')
            if configuration['allocation'] == 'learned':
                if priority is None:
                    raise ValueError('each learned configuration/seed requires a matching priority checkpoint')
                priority_path = checked(priority)
                if priority_path.name != 'checkpoint.json' or json.loads(priority_path.read_bytes())['seed'] != seed:
                    raise ValueError('priority checkpoint manifest/seed differs')
            elif priority is not None:
                raise ValueError('priority supplied for a non-learned allocation')
            for repetition in range(1,repetitions+1):
                job = dict(id=name+'-'+str(seed),candidate=name,seed=seed,
                           configuration=configuration,checkpoint=identity,priority=priority)
                if repetitions>1:
                    job['id'] += f'-repeat-{repetition}'
                    job['repetition'] = repetition
                jobs.append(job)
    if not jobs:
        raise ValueError('no resource candidates')
    if measurement_only:
        blocks = {}
        for job in jobs:
            blocks.setdefault((job['seed'], job['repetition']), []).append(job)
        rng = random.Random(1337)
        jobs = []
        for block in blocks.values():
            rng.shuffle(block)
            jobs.extend(block)
    output = fresh_directory(output)
    inputs = ('seed_inputs',) if 'seed_inputs' in spec else tuple(input_sets(spec)[str(SEEDS[0])])
    result = {k: copy.deepcopy(spec[k]) for k in ('protocol', 'fixture', 'seeds', 'objective', 'environment_lock', *inputs)}
    if 'v2v_ci_reference' in spec:
        result['v2v_ci_reference'] = copy.deepcopy(spec['v2v_ci_reference'])
    result['constraints'] = copy.deepcopy(limits)
    result.update(
        kind='rbf_resource_scan_plan_v1', jobs=jobs, source_sha256=sha_file(__file__), selection_split='train', equal_resources_claimed=False, full_dataset_verified=False)
    if gpu is not None:
        result.update(kind='rbf_resource_scan_plan_v2_GPU', GPU_runtime=copy.deepcopy(spec['GPU_runtime']),
                      GPU_source_sha256={str(p): sha_file(p) for p in source_files(True)})
    if 'seed_inputs' in spec:
        result['kind'] = 'rbf_resource_scan_plan_v3_seed_bound'
    if measurement_only:
        result.update(kind='rbf_resource_measurement_plan_v1', measurement_only=True,
                      randomized_candidate_order_within_seed_repetition=True, random_seed=1337)
    if 'repetitions_per_seed' in spec:
        result['repetitions_per_seed'] = repetitions
    write(output / 'plan.json', result)
    return result


def run_scan(plan_path, plan_sha256, output, *, python, evaluator_python, timeout=3600):
    plan_path = checked(dict(path=str(Path(plan_path).absolute()), sha256=plan_sha256))
    plan = json.loads(plan_path.read_bytes())
    PaperProtocol(**plan['protocol']).require_train()
    validate_plan_source(plan)
    for asset in bindings(plan):
        checked(asset)
    gpu = gpu_contract(plan)
    if platform.system() not in ('Darwin', 'Linux'):
        raise ValueError('ru_maxrss units not defined on this platform')
    for executable in (python, evaluator_python):
        if not Path(executable).is_absolute() or not Path(executable).is_file():
            raise ValueError('explicit existing Python executables required')
    if type(timeout) is not int or timeout <= 0:
        raise ValueError('positive subprocess timeout required')
    output = fresh_directory(output)
    source_hashes = {str(p): sha_file(p) for p in source_files(gpu is not None)}
    runtime = dict(
        source_sha256=source_hashes,
        device=gpu['device'] if gpu else 'cpu',
        system=platform.system(),
        machine=platform.machine(),
        platform=platform.platform(),
        python=dict(path=python, sha256=sha_file(python)),
        evaluator_python=dict(path=evaluator_python, sha256=sha_file(evaluator_python)),
        environment_lock=plan['environment_lock'],
        scan_source_sha256=sha_file(__file__),
        runner_source_sha256=sha_file(ROOT / 'tools/event_track_v2x/run_paper.py'),
        evaluator_source_sha256=sha_file(ROOT / 'tools/event_track_v2x/evaluate_paper.py'),
        evaluator_environment=dict(PYTHONPATH='removed', PYTHONHOME='removed', PYTHONNOUSERSITE='1'),
        threads={
            'OMP_NUM_THREADS': str(gpu['OMP_NUM_THREADS']) if gpu else '1',
            'OPENBLAS_NUM_THREADS': str(gpu['OPENBLAS_NUM_THREADS']) if gpu else '1'
        })
    if gpu:
        runtime.update(GPU_runtime=plan['GPU_runtime'], GPU_contract=gpu, actual_device_identity_in_trial_bindings=True)
    elif plan.get('measurement_only', False):
        runtime['threads'].update(CPU_ENV)
    write(output / 'runtime.json', runtime)
    completed = []
    by_seed = input_sets(plan)
    progress = ExperimentProgress('paper_resource_scan_jobs', len(plan['jobs']))
    try:
        for job in plan['jobs']:
            data = by_seed[str(job['seed'])]
            root = fresh_directory(output / job['id'])
            configuration = root / 'configuration.json'
            write(configuration, job['configuration'])
            run = root / 'replay'
            command = [
                python,
                str(ROOT / 'tools/event_track_v2x/run_paper.py'), 'replay', '--cache',
                str(checked(data['cache_manifest']).parent), '--cache-sha256', data['cache_manifest']['sha256'], '--schedule',
                str(checked(data['schedule'])), '--schedule-sha256', data['schedule']['sha256'], '--configuration',
                str(configuration), '--configuration-sha256',
                sha_file(configuration), '--dataset', plan['protocol']['dataset'], '--split', 'train', '--output',
                str(run)
            ]
            if 'nominal_admission' in data:
                admission = data['nominal_admission']
                command += ['--nominal-admission',str(checked(admission)),
                            '--nominal-admission-sha256',admission['sha256']]
            if 'v2v_ci_reference' in plan:
                reference = plan['v2v_ci_reference']
                command += ['--v2v-ci-reference', str(checked(reference)),
                            '--v2v-ci-reference-sha256', reference['sha256']]
            if plan['protocol'].get('evaluation_class','car') == 'vehicle':
                command += ['--evaluation-protocol','v2v4real-official-benchmark-vehicle-v1']
            for field in ('checkpoint', 'priority'):
                if job[field] is not None:
                    command += ['--' + field, str(checked(job[field]).parent), '--' + field + '-sha256', job[field]['sha256']]
            if gpu:
                command += ['--device', gpu['device'], '--resource-contract', str(checked(plan['GPU_runtime'])),
                            '--resource-contract-sha256', plan['GPU_runtime']['sha256']]
            elif plan.get('measurement_only', False):
                command.append('--cpu-resource')
            if plan['fixture']:
                command.append('--fixture')
            env = {**os.environ, **runtime['threads'], 'PYTHONDONTWRITEBYTECODE': '1'}
            # A fresh process for every trial makes process-lifetime peak RSS
            # method-specific. No process pool or reused GPU model instance.
            stage_seconds = {}
            for stage, argv in [('replay', command),
                                ('evaluation', [
                                    evaluator_python,
                                    str(ROOT / 'tools/event_track_v2x/evaluate_paper.py'), '--gt-manifest',
                                    str(checked(data['gt_manifest'])), '--gt-sha256', data['gt_manifest']['sha256'], '--replay',
                                    str(run), '--receipt-sha256', 'PENDING', '--output',
                                    str(root / 'evaluation')
                                ])]:
                if stage == 'evaluation':
                    argv[argv.index('PENDING')] = sha_file(run / 'receipt.json')
                stage_env = dict(env)
                if stage == 'evaluation':
                    # Keep the independent interpreter's own numerical/binary
                    # packages; the research/test PYTHONPATH may have another ABI.
                    stage_env.pop('PYTHONPATH', None)
                    stage_env.pop('PYTHONHOME', None)
                    stage_env['PYTHONNOUSERSITE'] = '1'
                stage_started = time.monotonic()
                returncode = run_stage_with_eta(argv, stage_env, root / (stage + '.stdout'),
                                                root / (stage + '.stderr'), timeout,
                                                job_id=job['id'], stage=stage)
                stage_seconds[stage] = time.monotonic()-stage_started
                if returncode:
                    raise RuntimeError(job['id'] + ' ' + stage + ' failed: ' + str(returncode))
            completed.append(
                dict(
                    id=job['id'],
                    process_wall_seconds=stage_seconds,
                    files={
                        name: sha_file(root / name)
                        for name in sorted(trial_files(gpu is not None, plan.get('measurement_only', False)))
                    }))
            if 'seed_inputs' in plan:
                completed[-1]['seed_inputs'] = data
            progress.update(len(completed), force=True)
        for asset in bindings(plan):
            checked(asset)
        if any(sha_file(p) != digest for p, digest in source_hashes.items()):
            raise ValueError('implementation changed during resource scan')
        if sha_file(plan_path) != plan_sha256 or any(sha_file(runtime[k]['path']) != runtime[k]['sha256']
                                                     for k in ('python', 'evaluator_python')) or sha_file(__file__) != plan['source_sha256']:
            raise ValueError('scan inputs or runtime changed')
        receipt = dict(
            kind='rbf_resource_scan_receipt_v1',
            status='completed',
            plan_sha256=plan_sha256,
            runtime_sha256=sha_file(output / 'runtime.json'),
            jobs=completed,
            fixture=plan['fixture'],
            full_dataset_verified=False,
            paper_results_verified=False)
        write(output / 'receipt.json', receipt)
        return receipt
    except BaseException as error:
        write(output / 'failure.json', dict(status='failed', completed_jobs=[j['id'] for j in completed], error=str(error)))
        raise


def freeze_scan(plan_path, plan_sha256, run, receipt_sha256, output, *, summarize_only=False):
    plan = json.loads(checked(dict(path=str(Path(plan_path).absolute()), sha256=plan_sha256)).read_bytes())
    PaperProtocol(**plan['protocol']).require_train()
    validate_plan_source(plan)
    measurement_only = plan.get('measurement_only', False)
    if summarize_only != measurement_only:
        raise ValueError('use summarize for measurement-only plans and freeze for constrained plans')
    for asset in bindings(plan):
        checked(asset)
    gpu = gpu_contract(plan)
    by_seed = input_sets(plan)
    events_by_seed = {seed:[json.loads(line) for line in checked(data['schedule']).read_bytes().splitlines() if line.strip()]
                      for seed,data in by_seed.items()}
    run = Path(run).absolute()
    receipt = json.loads(checked(dict(path=str(run / 'receipt.json'), sha256=receipt_sha256)).read_bytes())
    if (receipt['status'] != 'completed' or receipt['plan_sha256'] != plan_sha256 or receipt['fixture'] != plan['fixture']
            or sha_file(run / 'runtime.json') != receipt['runtime_sha256']):
        raise ValueError('scan evidence differs')
    if [r['id'] for r in receipt['jobs']] != [j['id'] for j in plan['jobs']]:
        raise ValueError('incomplete or reordered trial cohort')
    runtime = json.loads((run / 'runtime.json').read_bytes())
    if gpu and (runtime['device'] != gpu['device'] or runtime['GPU_contract'] != gpu or runtime['GPU_runtime'] != plan['GPU_runtime']):
        raise ValueError('scan GPU runtime differs from plan')
    scale = {'Darwin': 1, 'Linux': 1024}[runtime['system']]
    candidates = {}; GPU_hardware = CPU_runtime = None
    if measurement_only and not gpu and runtime['threads'] != CPU_ENV:
        raise ValueError('CPU scan thread settings differ')
    for job, evidence in zip(plan['jobs'], receipt['jobs']):
        seed = str(job['seed'])
        data, events = by_seed[seed],events_by_seed[seed]
        events_sha256 = hashlib.sha256(canonical(events)).hexdigest()
        if 'seed_inputs' in plan and evidence.get('seed_inputs') != data:
            raise ValueError('trial receipt seed inputs differ')
        root = run / job['id']
        required_files = trial_files(gpu is not None, measurement_only)
        if set(evidence['files']) != required_files:
            raise ValueError('incomplete artifact evidence')
        for name, sha in evidence['files'].items():
            if sha_file(root / name) != sha:
                raise ValueError('trial artifact changed')
        report = json.loads((root / 'evaluation/report.json').read_bytes())
        replay = json.loads((root / 'replay/receipt.json').read_bytes())
        recorded_plan = json.loads((root / 'replay/plan.json').read_bytes())
        costs = json.loads((root / 'replay/resources.json').read_bytes())
        if (report['protocol'] != plan['protocol'] or report['fixture'] != plan['fixture'] or report['status'] != 'evaluated' or replay['status'] != 'software_replay_completed'
                or recorded_plan['configuration'] != job['configuration'] or recorded_plan['cache_sha256'] != data['cache_manifest']['sha256']
                or recorded_plan['events_sha256'] != events_sha256 or replay['fixture'] != plan['fixture']
                or report['input_sha256'].get(str(root / 'replay/receipt.json')) != evidence['files']['replay/receipt.json']
                or report['input_sha256'].get(str(root / 'replay/predictions.jsonl')) != evidence['files']['replay/predictions.jsonl']
                or report['input_sha256'].get(data['gt_manifest']['path']) != data['gt_manifest']['sha256']):
            raise ValueError('trial metrics are not bound to the expected inputs')
        if ('nominal_admission' in data and recorded_plan['model_binding']['nominal_schedule_binding']['admission_sha256']
                != data['nominal_admission']['sha256']):
            raise ValueError('trial nominal admission differs')
        if ('v2v_ci_reference' in plan and recorded_plan['model_binding'].get('v2v_ci_reference_sha256')
                != plan['v2v_ci_reference']['sha256']):
            raise ValueError('trial V2V CI reference differs')
        if job['checkpoint'] is not None and (recorded_plan['model_binding']['seed'] != job['seed']
                                              or recorded_plan['model_binding']['checkpoint_sha256'] != job['checkpoint']['sha256']):
            raise ValueError('checkpoint seed differs')
        if measurement_only and not gpu:
            observed = recorded_plan['model_binding'].get('CPU_resource_runtime', {})
            if (observed.get('device') != 'cpu' or observed.get('machine') != runtime['machine']
                    or observed.get('torch_threads') != 1 or observed.get('torch_interop_threads') != 1):
                raise ValueError('CPU trial runtime or thread counts differ')
            if CPU_runtime is not None and observed != CPU_runtime:
                raise ValueError('resource scan mixed CPU runtimes or affinity')
            CPU_runtime = observed
        values = dict(
            peak_rss_bytes=replay['peak_rss_native_units'] * scale,
            state_file_bytes=sum(d['file_bytes'] for d in costs['databases'].values()),
            p95_seconds=costs['latency']['p95_seconds'],
            **costs['costs'])
        if gpu:
            from transvision.models.event_track_v2x.paper_gpu_resources import validate_trial
            measurements, hardware = validate_trial(root, gpu, plan['GPU_runtime']['sha256'], events, recorded_plan, replay)
            if GPU_hardware is not None and hardware != GPU_hardware:
                raise ValueError('resource scan mixed physical GPUs or runtime versions')
            GPU_hardware = hardware
            if (set(evidence['process_wall_seconds']) != {'replay', 'evaluation'}
                    or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                           for t in evidence['process_wall_seconds'].values())
                    or evidence['process_wall_seconds']['replay'] < measurements['replay_wall_seconds']):
                raise ValueError('invalid fresh-process timing evidence')
            values.update(measurements, replay_process_seconds=evidence['process_wall_seconds']['replay'])
        score = report['metrics'][plan['objective']]
        if measurement_only:
            import numpy as np

            timing = json.loads((root / 'replay/timings.json').read_bytes())
            if (replay['files']['timings.json'] != evidence['files']['replay/timings.json']
                    or len(timing) != replay['completed_events'] or len(timing) != len(events)
                    or [item['event'] for item in timing] != list(range(len(events)))):
                raise ValueError('measurement timing rows differ from the accepted replay')
            seconds = [item['seconds'] for item in timing]
            if (not seconds or any(type(s) not in (int,float) or not math.isfinite(s) or s < 0 for s in seconds)
                    or sum(seconds) <= 0):
                raise ValueError('finite positive measured stream duration required')
            wall = evidence['process_wall_seconds']
            if (set(wall) != {'replay','evaluation'}
                    or any(type(s) not in (int,float) or not math.isfinite(s) or s <= 0 for s in wall.values())
                    or wall['replay'] < sum(seconds)):
                raise ValueError('invalid fresh-process measurement timing')
            values.update(p50_seconds=float(np.quantile(seconds,.50)),
                          p95_seconds=float(np.quantile(seconds,.95)),p99_seconds=float(np.quantile(seconds,.99)),
                          maximum_seconds=max(seconds),events_per_replay_second=len(events)/wall['replay'],
                          events_per_stream_second=len(events)/sum(seconds),replay_process_seconds=wall['replay'])
        measured = values if measurement_only else {k:values[k] for k in plan['constraints']}
        if not math.isfinite(score) or any(not math.isfinite(value) or value < 0 for value in measured.values()):
            raise ValueError('nonfinite or negative measurement')
        trial = dict(seed=job['seed'],score=score,measured=measured)
        if measurement_only:
            trial['database_inventory'] = costs['databases']
            trial['event_count'] = len(events)
        else:
            trial['feasible'] = all(values[k]<=limit for k,limit in plan['constraints'].items())
        if 'repetition' in job:
            trial['repetition'] = job['repetition']
        candidates.setdefault(job['candidate'],[]).append(trial)
    summaries = []
    repetitions = plan.get('repetitions_per_seed',1)
    expected_trials = [(s,r) for s in SEEDS for r in range(1,repetitions+1)]
    for name, rows in sorted(candidates.items()):
        if sorted((r['seed'],r.get('repetition',1)) for r in rows)!=expected_trials:
            raise ValueError('missing three-seed candidate repetitions')
        summary = dict(candidate=name,mean_score=sum(r['score'] for r in rows)/len(rows),trials=rows)
        if not measurement_only:
            summary['feasible'] = all(r['feasible'] for r in rows)
        summaries.append(summary)
    if measurement_only:
        output = fresh_directory(output)
        result = dict(kind='rbf_train_resource_measurements_v1',status='measurements_read_back',
                      train_only=True,fixture=plan['fixture'],objective=plan['objective'],
                      repetitions_per_seed=repetitions,candidates=summaries,plan_sha256=plan_sha256,
                      receipt_sha256=receipt_sha256,equal_resources_claimed=False,
                      constrained_configuration_selected=False,exclusive_worker_independently_verified=False,
                      timing_definition=dict(quantiles='complete stream steps, including scoring and commit',
                                             replay_throughput='fresh replay process wall clock',
                                             stream_throughput='sum of stream step durations',
                                             warmup_removed=False))
        if 'seed_inputs' in plan:
            result['seed_inputs'] = by_seed
        if gpu:
            result.update(GPU_runtime=plan['GPU_runtime'],actual_GPU_hardware=GPU_hardware)
        elif CPU_runtime is not None:
            result['actual_CPU_runtime'] = CPU_runtime
        write(output / 'receipt.json',result)
        return result
    feasible = [r for r in summaries if r['feasible']]
    if not feasible:
        raise ValueError('no candidate meets all constraints on every seed; nothing frozen')
    direction = 1 if plan['objective'] == 'AMOTP' else -1
    selected = min(feasible, key=lambda r: (direction * r['mean_score'], r['candidate']))
    configuration = next(j['configuration'] for j in plan['jobs'] if j['candidate'] == selected['candidate'])
    output = fresh_directory(output)
    write(output / 'configuration.json', configuration)
    result = dict(
        kind='rbf_train_selected_configuration_v1',
        status='software_selection_frozen',
        selection_split='train',
        fixture=plan['fixture'],
        selected_candidate=selected['candidate'],
        objective=plan['objective'],
        constraints=plan['constraints'],
        candidates=summaries,
        plan_sha256=plan_sha256,
        receipt_sha256=receipt_sha256,
        configuration_sha256=sha_file(output / 'configuration.json'),
        full_dataset_verified=False,
        equal_resources_claimed=False,
        paper_results_verified=False,
        deterministic_baseline_seeds='repeated fresh-process trials, not independently trained models')
    if gpu:
        result.update(GPU_runtime=plan['GPU_runtime'], actual_GPU_hardware=GPU_hardware,
                      memory_target_independently_accepted=False, warmup_measured_separately=True,
                      GPU_device_usage_includes_other_processes=True, exclusive_GPU_use_independently_verified=False)
    if 'seed_inputs' in plan:
        result['seed_inputs'] = by_seed
    if 'repetitions_per_seed' in plan:
        result['repetitions_per_seed'] = repetitions
    write(output / 'receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--spec', required=True)
    plan.add_argument('--output', required=True)
    run = sub.add_parser('run')
    freeze = sub.add_parser('freeze')
    summarize = sub.add_parser('summarize')
    for command in (run, freeze, summarize):
        for key in ('plan', 'plan-sha256', 'output'):
            command.add_argument('--' + key, required=True)
    run.add_argument('--python', required=True)
    run.add_argument('--evaluator-python', required=True)
    run.add_argument('--timeout', type=int, default=3600)
    for command in (freeze, summarize):
        command.add_argument('--run', required=True)
        command.add_argument('--receipt-sha256', required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        result = plan_scan(json.loads(Path(args.spec).read_bytes()), args.output)
    elif args.command == 'run':
        result = run_scan(args.plan, args.plan_sha256, args.output, python=args.python, evaluator_python=args.evaluator_python, timeout=args.timeout)
    else:
        result = freeze_scan(args.plan, args.plan_sha256, args.run, args.receipt_sha256, args.output,
                             summarize_only=args.command=='summarize')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
