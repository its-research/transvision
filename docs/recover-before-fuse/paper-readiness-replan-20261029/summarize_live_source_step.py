"""Join one saved read-only observation with its preceding production record."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
BJT = datetime.timezone(datetime.timedelta(hours=8))


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', type=Path, required=True)
    ap.add_argument('--previous-teacher', type=Path, required=True)
    ap.add_argument('--step-dir', type=Path, required=True)
    ap.add_argument('--source-observation', type=Path, help='Saved current source-rank observation')
    args = ap.parse_args()
    step = args.step_dir.resolve()
    assert step.parent == HERE and step.is_dir()
    live = load(args.live)
    assert live['read_only'] and not live['errors'], live['errors']
    prior = load(args.previous_teacher)
    assert ref(prior['platform_observation']['path']) == prior['platform_observation']
    earlier = load(prior['platform_observation']['path'])
    current_task = live['tasks']['teacher3407']
    previous_task = earlier['tasks']['teacher3407']
    assert current_task['id'] == previous_task['id'] == prior['task_id']
    assert current_task['platform_started'] == previous_task['platform_started'] == prior['same_attempt_start']
    now = datetime.datetime.now(BJT)
    counts = {sid: dict(row) for sid, row in prior['per_sequence_latest_actual_counts_with_age'].items()}
    for row in counts.values():
        assert ref(row['evidence']['path']) == row['evidence']
        row['this_current_log_window'] = False
    stage_rows = {}
    for item in current_task['structured']:
        data = item['data']
        if data.get('phase') != 'sequence_internal_progress':
            continue
        sid = data['sequence']
        child = data.get('child_record') or {}
        progress = child.get('progress')
        if not isinstance(progress, dict) or 'completed_events' not in progress:
            continue
        stage_rows.setdefault(sid, {})[progress.get('stage', 'unknown')] = item
        if sid not in counts or item['timestamp'] >= counts[sid]['server_timestamp_ms']:
            counts[sid] = dict(progress=progress, server_timestamp_ms=item['timestamp'],
                               server_received_BJT=datetime.datetime.fromtimestamp(item['timestamp']/1000, BJT).isoformat(),
                               evidence=ref(args.live), this_current_log_window=True)
    updates = {}
    for sid, row in counts.items():
        row['age_seconds_at_summary'] = now.timestamp() - row['server_timestamp_ms']/1000
        row.pop('age_seconds_at_current_observation', None)
        before = prior['per_sequence_latest_actual_counts_with_age'].get(sid)
        if before is None or row['progress'] != before['progress']:
            updates[sid] = dict(before=before['progress'] if before else None, after=row['progress'])
    cpu = {}
    for sid, row in current_task['per_sequence_CPU'].items():
        before = previous_task['per_sequence_CPU'][sid]
        assert row['observed_at_ms'] >= before['observed_at_ms'] and row['CPU_seconds'] >= before['CPU_seconds']
        cpu[sid] = dict(latest=row, since_prior_platform_CPU_delta_seconds=row['CPU_seconds']-before['CPU_seconds'],
                        sample_timestamp_delta_seconds=(row['observed_at_ms']-before['observed_at_ms'])/1000,
                        previous_observation=ref(prior['platform_observation']['path']))
    teacher = dict(at=now.isoformat(), platform_observation=ref(args.live),
                   same_attempt_start=current_task['platform_started'], task_id=current_task['id'], status=current_task['status'],
                   platform_wall_seconds=current_task['platform_wall_seconds'],
                   per_sequence_latest_actual_counts_with_age=counts,
                   current_window_per_stage_production=stage_rows, CPU_increment_evidence=cpu,
                   new_progress_since_previous_platform_observation=updates,
                   new_complete_independent_sequences=0, artifact_count=len(current_task['artifacts']),
                   artifacts=current_task['artifacts'], CPU_growth_alone_is_not_valid_computation_proof=True,
                   actual_call_stack_available=False, ETA=None, no_task_changed=True)
    teacher_file = step / 'teacher3407-current-production-evidence.json'
    save(teacher_file, teacher)
    workers = [w for w in live['workers'] if w['id'].startswith('10.100.34.18-A100:gpu')]
    occupied = set()
    active = []
    for worker in workers:
        if worker.get('task'):
            physical = set(map(int, worker['id'].split(':gpu', 1)[1].split(',')))
            occupied.update(physical)
            active.append(dict(worker=worker['id'], task=worker['task'], physical_gpus=sorted(physical)))
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    physical = dict(at=now.isoformat(), platform_observation=ref(args.live), active_worker_bindings=active,
                    occupied_physical_gpus=sorted(occupied), idle_candidate_four_card_groups=[g for g in groups if not set(g)&occupied],
                    hardware_environment_admitted=False, new_mainforest_attempt_started=False,
                    route='A100 through ClearML only', external_jobs_changed=False,
                    note='Empty worker records do not override overlapping whole-machine bindings. Free physical groups still need fresh environment admission.')
    physical_file = step / 'A100-physical-admission-observation.json'
    save(physical_file, physical)
    source_file = args.source_observation or step / 'rank3-transfer-observation.json'
    source = load(source_file)
    readback_file = HERE / 'priority-source-aware-transition/full46-groups-readback-20261029/report-readback-and-coverage.json'
    readback = load(readback_file)
    assert readback['sequence_count'] == 46 and readback['new_qualified_sequences'] == 0
    original_step = load(HERE / 'priority-source-aware-transition/full46-groups-readback-20261029/step.json')
    result = dict(original_step, at=now.isoformat(),
                  classification='full_groups_source_format_readback_and_bounded_live_check',
                  reason='Bounded saved platform and source observation. Production counter changes are recorded separately from CPU growth. This observer does not execute numerical checks or launch transfers; any such action requires its separate current step evidence.',
                  current_live_evidence=[ref(args.live), ref(source_file), ref(teacher_file), ref(physical_file)],
                  teacher_new_production_counter_updates=updates,
                  source_transfer_progress_BJT=source['progress_observation_BJT'])
    save(step / 'step.json', result)
    print(json.dumps(dict(step=ref(step / 'step.json'), teacher_status=teacher['status'],
                          teacher_wall_seconds=teacher['platform_wall_seconds'],
                          latest_counts={sid: row['progress'] for sid, row in counts.items()}, new_counter_updates=updates,
                          CPU_delta_seconds={sid: row['since_prior_platform_CPU_delta_seconds'] for sid, row in cpu.items()},
                          source_rank=source['rank'], source_compressed_bytes=source['latest_stream_progress']['compressed_bytes'] if source['latest_stream_progress'] else None,
                          source_wall_seconds=source['wall_seconds'], A100_idle_physical_groups=physical['idle_candidate_four_card_groups'],
                          new_numerical_qualifications=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
