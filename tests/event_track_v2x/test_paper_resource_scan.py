"""Synthetic-only train selection, real fresh processes and independent
evaluation."""
import copy
import datetime
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest
from test_paper_pipeline import native_frame

from tools.event_track_v2x.scan_paper_resources import freeze_scan, plan_scan, run_scan, run_stage_with_eta
from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file
from transvision.models.event_track_v2x.forest_cache_stream import CacheDelivery
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache, write_native_cache
from transvision.models.event_track_v2x.paper_nominal_clock import FORMAL_DELAYS_US, NOMINAL_ID, PERIOD_US
from transvision.models.event_track_v2x.paper_protocol import SEEDS, PaperProtocol
from transvision.models.event_track_v2x.paper_runtime import default_configuration
from transvision.models.event_track_v2x.tracking_v2 import physical_world


def bound(path):
    return dict(path=str(path), sha256=sha_file(path))


def asset(path, value):
    path.write_bytes(canonical(value))
    return bound(path)


@pytest.fixture
def spec(tmp_path):
    root = tmp_path / 'cache'
    frames = [native_frame(1,sequence_id=s,dataset_split='train',
                           box_reference_timestamp_us=0,source_image_timestamp_us=0) for s in ('0003','0007')]
    mapping = [dict(sequence_id=f.metadata['sequence_id'],frame_id=f.metadata['frame_id'],frame_index=0) for f in frames]
    clock = dict(protocol_id=NOMINAL_ID,period_us=PERIOD_US,measured=False)
    mapping_asset = asset(tmp_path/'mapping.json',dict(clock,mapping=mapping,
                              mapping_sha256=hashlib.sha256(canonical(mapping)).hexdigest()))
    clock_asset = asset(tmp_path/'clock.json',clock)
    formal = asset(tmp_path/'formal.json',dict(clock,dataset='v2v4real',nominal_rate_hz=10,
                   communication_delay_kind='artificially_injected',
                   remote_delay_conditions_us=list(FORMAL_DELAYS_US),deadline_us=PERIOD_US,max_age_us=PERIOD_US,
                   candidate_protocol=PaperProtocol('v2v4real','train').candidates,
                   split_policy={'development':'official_train','final_evaluation':'official_test'}))
    projection = tmp_path/'projection.jsonl'
    projection.write_bytes(b''.join(canonical(dict(sequence_id=row['sequence_id'],cav_id='0',
                           frame_key=row['frame_id'],frame_ordinal=0))+b'\n' for row in mapping))
    projected = bound(projection)
    nominal = asset(tmp_path/'nominal.json',dict(formal_config=formal,source_clock=clock_asset,
                                               mapping=mapping_asset,projection=projected))
    producer = dict(fit_split='train',clock_sha256=clock_asset['sha256'],projection_frames_sha256=projected['sha256'])
    digest = write_native_cache(root,frames,split='train',producer=producer,fixture=True)
    cache = NativePaperCache(root, digest)
    events, gt = [], []
    for seq in ('0003', '0007'):
        entry, metadata = next(v for k, v in cache.index.items() if k[0] == seq)
        entry, metadata = json.loads(entry), json.loads(metadata)
        frame_id = metadata['frame_id']
        delivery = CacheDelivery(seq,'vehicle-side',frame_id,0,entry['frame_sha256'])
        frame = cache.load_arrived(delivery,PERIOD_US)
        means,_ = physical_world(frame,[0],0)
        events.append(dict(sequence_id=seq,frame_id=frame_id,reference_us=0,decision_us=PERIOD_US,event_id='e',
                           deliveries=[asdict(delivery)]))
        gt.append(
            dict(
                sequence_id=seq,
                frame_id=frame_id,
                box_reference_timestamp_us=0,
                ego_translation_world=metadata['lidar_to_world_translation'],
                objects=[dict(track_id='synthetic', class_label='car', mean=means[0].tolist())]))
    schedule, gt_file = tmp_path / 'schedule.jsonl', tmp_path / 'gt.jsonl'
    schedule.write_bytes(b''.join(canonical(e) + b'\n' for e in events))
    gt_file.write_bytes(b''.join(canonical(g) + b'\n' for g in gt))
    protocol = asdict(PaperProtocol('v2v4real', 'train'))
    gt_manifest = asset(
        tmp_path / 'gt-manifest.json',
        dict(
            kind='rbf_paper_evaluation_gt_v1',
            protocol=protocol,
            fixture=True,
            ground_truth=dict(path='gt.jsonl', sha256=sha_file(gt_file)),
            roi=dict(kind='strict_radial_xy', radius_m=50.),
            sequence_clusters={
                '0003': 'a',
                '0007': 'b'
            },
            frames=2))
    configuration = dict(default_configuration('geometry'),nominal_schedule=dict(
                         remote_delay_us=0,deadline_us=PERIOD_US,max_age_us=PERIOD_US))
    return dict(
        protocol=protocol,
        fixture=True,
        seeds=list(SEEDS),
        objective='HOTA',
        constraints=dict(peak_rss_bytes=1e12, state_file_bytes=1e10, p95_seconds=60.),
        cache_manifest=bound(root / 'manifest.json'),
        schedule=bound(schedule),
        gt_manifest=gt_manifest,
        nominal_admission=nominal,
        environment_lock=asset(tmp_path / 'fixture-environment.json', dict(fixture=True, purpose='software test')),
        candidates=[dict(name='geometry',configuration=asset(tmp_path/'geometry.json',configuration))])


def test_scan_plan_freezes_configs_and_rejects_split_seed_or_asset_changes(tmp_path, spec):
    plan = plan_scan(spec, tmp_path / 'plan')
    assert len(plan['jobs']) == 3 and not plan['full_dataset_verified']
    assert plan['jobs'][0]['configuration']['method'] == 'geometry'
    with pytest.raises(ValueError, match='new directory'):
        plan_scan(spec, tmp_path / 'plan')
    for changed in (dict(spec, protocol=asdict(PaperProtocol('v2v4real', 'official_test'))), dict(spec, seeds=[1337]), dict(spec, constraints={'p95_seconds': float('nan')})):
        with pytest.raises(ValueError):
            plan_scan(changed, tmp_path / 'rejected')
        assert not (tmp_path / 'rejected').exists()
    Path(spec['schedule']['path']).write_text('changed')
    with pytest.raises(ValueError, match='changed asset'):
        plan_scan(spec, tmp_path / 'changed')


def test_learned_candidates_require_actual_checkpoints(tmp_path, spec):
    candidate = dict(
        name='rbf',
        configuration=asset(tmp_path / 'rbf.json', default_configuration('rbf')),
        checkpoints={str(s): dict(path=str(tmp_path / 'absent'), sha256='0' * 64)
                     for s in SEEDS})
    with pytest.raises(ValueError, match='changed asset'):
        plan_scan(dict(spec, candidates=[candidate]), tmp_path / 'plan')
    assert not (tmp_path / 'plan').exists()


def test_failed_worker_preserves_failure_without_completion_receipt(tmp_path, spec, monkeypatch):
    plan_scan(spec, tmp_path / 'plan')

    def fail(argv, env, stdout_path, stderr_path, timeout, *, job_id, stage):
        Path(stdout_path).write_bytes(b'')
        Path(stderr_path).write_bytes(b'synthetic failure')
        return 23

    monkeypatch.setattr('tools.event_track_v2x.scan_paper_resources.run_stage_with_eta', fail)
    with pytest.raises(RuntimeError, match='failed: 23'):
        run_scan(tmp_path / 'plan/plan.json', sha_file(tmp_path / 'plan/plan.json'), tmp_path / 'run', python=sys.executable, evaluator_python=sys.executable, timeout=60)
    assert not (tmp_path / 'run/receipt.json').exists()
    failure = json.loads((tmp_path / 'run/failure.json').read_bytes())
    assert failure['completed_jobs'] == []
    assert (tmp_path / 'run/geometry-1337/replay.stderr').read_bytes() == b'synthetic failure'


@pytest.mark.parametrize('measurement_only',[False,True])
def test_seed_inputs_are_bound_from_plan_through_freeze(tmp_path, spec, monkeypatch, measurement_only):
    shared = {key:spec.pop(key) for key in ('cache_manifest','schedule','gt_manifest','nominal_admission')}
    seed_inputs = {}
    for seed in SEEDS:
        location = tmp_path/f'input-{seed}'
        location.mkdir()
        seed_inputs[str(seed)] = {}
        for key,source in shared.items():
            path = location/Path(source['path']).name
            path.write_bytes(Path(source['path']).read_bytes()+b' '*seed)
            seed_inputs[str(seed)][key] = bound(path)
    spec['seed_inputs'] = seed_inputs
    spec['repetitions_per_seed'] = 3
    if measurement_only:
        with pytest.raises(ValueError,match='no constraints'):
            plan_scan(dict(spec,measurement_only=True),tmp_path/'mixed')
        spec.pop('constraints')
        spec['measurement_only'] = True
        reference = tmp_path/'reference.py'
        reference.write_text('# synthetic reference binding\n')
        spec['v2v_ci_reference'] = bound(reference)
        spec['candidates'].append(dict(spec['candidates'][0],name='geometry-second'))
    with pytest.raises(ValueError,match='all three seeds'):
        plan_scan(dict(spec,seed_inputs={'1337':seed_inputs['1337']}),tmp_path/'missing')
    plan = plan_scan(spec,tmp_path/'plan')
    expected_kind = 'rbf_resource_measurement_plan_v1' if measurement_only else 'rbf_resource_scan_plan_v3_seed_bound'
    assert plan['kind']==expected_kind and plan['seed_inputs']==seed_inputs
    assert {(job['seed'],job['repetition']) for job in plan['jobs']}=={(s,r) for s in SEEDS for r in (1,2,3)}

    def stage(argv, env, stdout_path, stderr_path, timeout, *, job_id, stage):
        seed = job_id.rsplit('-repeat-',1)[0].rsplit('-',1)[-1]
        data = seed_inputs[seed]
        output = Path(argv[argv.index('--output')+1])
        output.mkdir()
        argument = lambda flag: argv[argv.index(flag)+1]
        if stage=='replay':
            for flag,key in (('--cache-sha256','cache_manifest'),('--schedule','schedule'),('--nominal-admission','nominal_admission')):
                assert argument(flag)==data[key]['sha256' if key=='cache_manifest' else 'path']
            events = [json.loads(line) for line in Path(argument('--schedule')).read_bytes().splitlines() if line.strip()]
            model_binding = {'nominal_schedule_binding': {'admission_sha256': data['nominal_admission']['sha256']}}
            if measurement_only:
                import platform
                from transvision.models.event_track_v2x.paper_cpu_resources import CPU_ENV

                assert '--cpu-resource' in argv and all(env[name] == value for name, value in CPU_ENV.items())
                model_binding['CPU_resource_runtime'] = dict(
                    device='cpu', machine=platform.machine(), torch_threads=1, torch_interop_threads=1)
                assert argument('--v2v-ci-reference') == spec['v2v_ci_reference']['path']
                assert argument('--v2v-ci-reference-sha256') == spec['v2v_ci_reference']['sha256']
                model_binding['v2v_ci_reference_sha256'] = argument('--v2v-ci-reference-sha256')
            asset(output/'plan.json',dict(configuration=plan['jobs'][0]['configuration'],
                cache_sha256=data['cache_manifest']['sha256'],events_sha256=hashlib.sha256(canonical(events)).hexdigest(),
                model_binding=model_binding))
            replay = dict(status='software_replay_completed',fixture=True,peak_rss_native_units=10)
            if measurement_only:
                timing = asset(output/'timings.json',[dict(event=i,seconds=(i+1)/1e6) for i in range(len(events))])
                replay.update(completed_events=len(events),files={'timings.json':timing['sha256']})
            asset(output/'receipt.json',replay)
            asset(output/'resources.json',dict(databases={},latency={'p95_seconds':.01},costs={}))
            (output/'predictions.jsonl').write_bytes(b'{}\n')
        else:
            assert argument('--gt-manifest')==data['gt_manifest']['path']
            replay = Path(argument('--replay'))
            inputs = {str(replay/name):sha_file(replay/name) for name in ('receipt.json','predictions.jsonl')}
            inputs[data['gt_manifest']['path']] = data['gt_manifest']['sha256']
            asset(output/'report.json',dict(protocol=plan['protocol'],fixture=True,status='evaluated',
                                           input_sha256=inputs,metrics={'HOTA':.5}))
        return 0

    monkeypatch.setattr('tools.event_track_v2x.scan_paper_resources.run_stage_with_eta',stage)
    plan_path = tmp_path/'plan/plan.json'
    run = tmp_path/'run'
    assert len(run_scan(plan_path,sha_file(plan_path),run,python=sys.executable,
                        evaluator_python=sys.executable)['jobs'])==(18 if measurement_only else 9)
    receipt_path = run/'receipt.json'
    result = freeze_scan(plan_path,sha_file(plan_path),run,sha_file(receipt_path),tmp_path/'freeze',
                         summarize_only=measurement_only)
    assert result['repetitions_per_seed']==3
    if measurement_only:
        assert result['constrained_configuration_selected'] is False
        assert result['actual_CPU_runtime']['torch_interop_threads'] == 1
        assert result['equal_resources_claimed'] is False and 'selected_candidate' not in result
        assert not (tmp_path/'freeze/configuration.json').exists()
        assert all(trial['measured']['p99_seconds']==pytest.approx(1.99e-6)
                   for candidate in result['candidates'] for trial in candidate['trials'])
        with pytest.raises(ValueError,match='use summarize'):
            freeze_scan(plan_path,sha_file(plan_path),run,sha_file(receipt_path),tmp_path/'wrong-mode')
    else:
        assert result['seed_inputs']==seed_inputs
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt['jobs'][0]['seed_inputs']==seed_inputs['1337']
    if measurement_only:
        replay_plan = run/receipt['jobs'][0]['id']/'replay/plan.json'
        original = replay_plan.read_bytes()
        changed = json.loads(original)
        changed['model_binding']['v2v_ci_reference_sha256'] = '0'*64
        replay_plan.write_bytes(canonical(changed))
        receipt['jobs'][0]['files']['replay/plan.json'] = sha_file(replay_plan)
        receipt_path.write_bytes(canonical(receipt))
        with pytest.raises(ValueError, match='trial V2V CI reference differs'):
            freeze_scan(plan_path,sha_file(plan_path),run,sha_file(receipt_path),tmp_path/'wrong-ci',
                        summarize_only=True)
        replay_plan.write_bytes(original)
        receipt['jobs'][0]['files']['replay/plan.json'] = sha_file(replay_plan)
    receipt['jobs'][0]['seed_inputs']=seed_inputs['2027']
    receipt_path.write_bytes(canonical(receipt))
    with pytest.raises(ValueError,match='receipt seed inputs differ'):
        freeze_scan(plan_path,sha_file(plan_path),run,sha_file(receipt_path),tmp_path/'wrong-seed',
                    summarize_only=measurement_only)


def test_child_eta_forwards_only_progress_and_keeps_original_logs(tmp_path, capsys):
    code = ('import json; '
            'print(json.dumps(dict(kind="rbf_experiment_progress_v1", stage="paper_replay_events", '
            'completed=2, total=4, eta_seconds=3, credential="must-not-forward")), flush=True); '
            'print("private child diagnostic", flush=True)')
    stdout, stderr = tmp_path / 'child.stdout', tmp_path / 'child.stderr'
    returncode = run_stage_with_eta([sys.executable, '-c', code], dict(os.environ), stdout,
                                    stderr, 10, job_id='fixture-1337', stage='replay')
    assert returncode == 0 and stderr.read_bytes() == b''
    assert b'must-not-forward' in stdout.read_bytes()
    public = capsys.readouterr().out
    rows = [json.loads(line) for line in public.splitlines()]
    assert len(rows) == 1
    finish = rows[0].pop('estimated_finish_utc')
    assert abs((datetime.datetime.fromisoformat(finish) -
                datetime.datetime.now(datetime.timezone.utc)).total_seconds() - 3) < 2
    assert rows == [dict(kind='rbf_child_experiment_progress_v1', job_id='fixture-1337',
                         subprocess_stage='replay', stage='paper_replay_events', completed=2,
                         total=4, eta_seconds=3, eta_status='estimated',
                         experiment_acceptance_proven=False)]
    assert 'must-not-forward' not in public and 'private child diagnostic' not in public


def test_child_eta_is_visible_before_child_exits(tmp_path, capsys):
    code = ('import json,time; '
            'print(json.dumps(dict(kind="rbf_experiment_progress_v1", stage="paper_replay_events", '
            'completed=1, total=4, eta_seconds=9)), flush=True); time.sleep(3)')
    result = []

    def run():
        result.append(run_stage_with_eta([sys.executable, '-c', code], dict(os.environ),
                                         tmp_path / 'live.stdout', tmp_path / 'live.stderr',
                                         10, job_id='fixture-2027', stage='replay'))

    worker = threading.Thread(target=run)
    worker.start()
    visible = ''
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline and 'rbf_child_experiment_progress_v1' not in visible:
        visible += capsys.readouterr().out
        time.sleep(.05)
    assert 'rbf_child_experiment_progress_v1' in visible and worker.is_alive()
    worker.join(timeout=5)
    assert not worker.is_alive() and result == [0]


@pytest.mark.parametrize('max_rss', [1e12, 1., None])
def test_fresh_process_scan_and_independent_train_freeze(tmp_path, spec, max_rss):
    if max_rss is None:
        data = {key:spec.pop(key) for key in ('cache_manifest', 'schedule', 'gt_manifest', 'nominal_admission')}
        spec['seed_inputs'] = {str(seed): data for seed in SEEDS}
        spec['measurement_only'] = True
        spec['repetitions_per_seed'] = 3
        spec.pop('constraints')
    else:
        spec['constraints']['peak_rss_bytes'] = max_rss
    evaluator = os.environ.get('RBF_EVALUATOR_PYTHON')
    if not evaluator:
        pytest.skip('independent evaluator environment not supplied')
    from transvision.models.event_track_v2x import tracking_v2

    spec['v2v_ci_reference'] = bound(Path(tracking_v2.__file__).resolve())
    plan_scan(spec, tmp_path / 'plan')
    plan_path = tmp_path / 'plan/plan.json'
    receipt = run_scan(plan_path, sha_file(plan_path), tmp_path / 'run', python=sys.executable, evaluator_python=evaluator, timeout=60)
    assert receipt['fixture'] and len(receipt['jobs']) == (9 if max_rss is None else 3)
    assert not receipt['paper_results_verified']
    for job in receipt['jobs']:
        replay_plan = json.loads((tmp_path/'run'/job['id']/'replay/plan.json').read_bytes())
        assert replay_plan['model_binding']['v2v_ci_reference_sha256'] == spec['v2v_ci_reference']['sha256']
    if max_rss is None:
        summary = freeze_scan(plan_path, sha_file(plan_path), tmp_path/'run',
                              sha_file(tmp_path/'run/receipt.json'), tmp_path/'summary', summarize_only=True)
        assert len(summary['candidates'][0]['trials']) == 9
        observed = summary['actual_CPU_runtime']
        assert observed['device'] == 'cpu' and observed['torch_threads'] == observed['torch_interop_threads'] == 1
        assert len(observed['assignment_binary_sha256']) == 64
        return
    if max_rss == 1.:
        with pytest.raises(ValueError, match='no candidate meets'):
            freeze_scan(plan_path, sha_file(plan_path), tmp_path / 'run', sha_file(tmp_path / 'run/receipt.json'), tmp_path / 'freeze')
        assert not (tmp_path / 'freeze').exists()
        return
    frozen = freeze_scan(plan_path, sha_file(plan_path), tmp_path / 'run', sha_file(tmp_path / 'run/receipt.json'), tmp_path / 'freeze')
    assert frozen['selected_candidate'] == 'geometry' and frozen['selection_split'] == 'train'
    assert not frozen['equal_resources_claimed'] and not frozen['full_dataset_verified']
    assert len(frozen['candidates'][0]['trials']) == 3
    assert all(t['measured']['peak_rss_bytes'] > 0 for t in frozen['candidates'][0]['trials'])
    assert json.loads((tmp_path/'freeze/configuration.json').read_bytes()) == json.loads(
        Path(spec['candidates'][0]['configuration']['path']).read_bytes())
    with pytest.raises(ValueError, match='new directory'):
        freeze_scan(plan_path, sha_file(plan_path), tmp_path / 'run', sha_file(tmp_path / 'run/receipt.json'), tmp_path / 'freeze')
    damaged_receipt = copy.deepcopy(receipt)
    del damaged_receipt['jobs'][0]['files']['replay/resources.json']
    receipt_path = tmp_path / 'run/receipt.json'
    receipt_path.write_bytes(canonical(damaged_receipt))
    with pytest.raises(ValueError, match='incomplete artifact evidence'):
        freeze_scan(plan_path, sha_file(plan_path), tmp_path / 'run', sha_file(receipt_path), tmp_path / 'incomplete')
    receipt_path.write_bytes(canonical(receipt))
    report = tmp_path / 'run/geometry-1337/evaluation/report.json'
    data = json.loads(report.read_bytes())
    data['metrics']['HOTA'] = .987654321
    report.write_bytes(canonical(data))
    with pytest.raises(ValueError, match='artifact changed'):
        freeze_scan(plan_path, sha_file(plan_path), tmp_path / 'run', sha_file(tmp_path / 'run/receipt.json'), tmp_path / 'changed')
    assert not (tmp_path / 'changed').exists()
