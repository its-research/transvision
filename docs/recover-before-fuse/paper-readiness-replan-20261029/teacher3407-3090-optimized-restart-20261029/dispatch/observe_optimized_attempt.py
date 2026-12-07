"""One read-only ClearML observation, with CPU time separate from wall time.

This does not collect numerical acceptance, submit, stop, or retry any task.
Recent logs are bounded; an absent row is not proof that a sequence did not run.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent
TZ = dt.timezone(dt.timedelta(hours=8))


def summarize(events):
    records = []
    for event in events:
        for line in event.get('msg', '').splitlines():
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(row, dict) and 'phase' in row:
                records.append((event.get('timestamp', 0), row))
    records.sort(key=lambda item: (item[1].get('observed_epoch', item[0] / 1000), item[0]))
    sequences = {}
    for timestamp, row in records:
        sid = row.get('sequence')
        if not sid:
            continue
        item = sequences.setdefault(sid, {'CPU_samples': [], 'latest_internal_by_phase': {}})
        phase = row['phase']
        if phase == 'sequence_numeric_begin':
            item['numeric_begin'] = row
        elif phase == 'sequence_CPU_sample':
            item['CPU_samples'].append(row)
        elif phase == 'sequence_internal_progress':
            child = row.get('child_record')
            if isinstance(child, dict):
                key = str(child.get('mode', 'production')) + '/' + str(child.get('phase', child.get('kind', 'unknown')))
                item['latest_internal_by_phase'][key] = child
                progress = child.get('progress')
                if isinstance(progress, dict) and isinstance(progress.get('label_counts'), dict):
                    item['latest_label_progress'] = child
        elif phase == 'sequence_independent_complete':
            item['report_registered'] = row
        elif phase in ('sequence_download_begin', 'sequence_download_complete'):
            item[phase] = row
    for sid, item in sequences.items():
        samples = item.pop('CPU_samples')[-2:]
        item['last_CPU_samples'] = samples
        item['CPU_scope'] = 'controller_only_not_numeric_children' if sid == 'paired0087' else 'direct_process_only'
        if len(samples) == 2:
            before, after = samples
            wall = after['wall_seconds'] - before['wall_seconds']
            cpu = after['CPU_seconds'] - before['CPU_seconds']
            item['comparable_CPU_delta'] = {'wall_seconds': wall, 'CPU_seconds': cpu,
                'equivalent_cores': cpu / wall if wall > 0 and cpu >= 0 else None,
                'proves_numerical_progress_alone': False}
    return sequences


def add_source_phase_denominators(result):
    """Bind phase-only label totals to the actual registered startup manifest."""
    folder=P/'replacement-startup-readback'
    check=json.loads((folder/'readback.json').read_bytes())
    record=check['records']['attempt']
    path=folder/'attempt.json'
    data=path.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    assert digest==record['file']['sha256'] and len(data)==record['file']['bytes']
    attempt=json.loads(data)
    assert attempt==record['value']
    assert result['task_id']==attempt['task_id']==check['task_id']
    assert any(a['sha256']==digest and a['bytes']==len(data) for a in result['artifacts'].values())
    manifest_path=P.parent/'entry/candidate-input-manifest.json'
    raw=manifest_path.read_bytes()
    manifest_sha=hashlib.sha256(raw).hexdigest()
    assert manifest_sha==attempt['authorization']['candidate_manifest_sha256']
    manifest=json.loads(raw)
    counter=P.parent/'entry/teacher_jumps_scope.py'
    assert hashlib.sha256(counter.read_bytes()).hexdigest()==manifest['verification_source_chain']['effective_runtime_files']['runtime/teacher_jumps_scope.py']
    rows={r['sequence_id']:r for r in manifest['rows']}
    assert len(rows)==46
    for sid,item in result['sequences'].items():
        if sid=='paired0087':continue
        row=rows[sid]
        expected=row['serialized_counts']['labels']
        assert type(expected) is int and expected>=0
        item['source_phase_denominator']={'events':row['serialized_counts']['events'],
            'labels_each_phase':expected,'producer_task':row['source_task'],
            'archive_sha256':row['archive_sha256'],
            'manifest_sha256':manifest_sha,'numeric_and_trajectory_are_same_labels_not_distinct_events':True,
            'source_serialization_is_not_independent_numeric_acceptance':True}
        progress=item.get('latest_label_progress',{}).get('progress')
        if progress is None:
            progress=item['latest_internal_by_phase'].get('production/frozen_target_progress',{}).get('progress')
        if progress is None:continue
        if 'label_counts' not in progress:
            item['label_counts_unavailable_in_bounded_logs']=True
            continue
        item['phase_label_coverage']={}
        for phase,counts in progress['label_counts'].items():
            assert phase in ('numeric','trajectory')
            started,completed=counts['started'],counts['completed']
            assert type(started) is int and type(completed) is int
            assert 0<=completed<=started<=expected
            item['phase_label_coverage'][phase]={'completed':completed,'expected':expected,
                'started':started,'phase_only_not_whole_sequence_acceptance':True}
    result['phase_denominators_bound_to_registered_startup']=True
    result['phase_counts_do_not_qualify_whole_sequence_or_full_work_package']=True
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', type=Path, default=P / 'replace-state.json')
    a = ap.parse_args()
    state = json.loads(a.state.read_bytes())
    task_id = state['task_id']
    assert task_id
    from clearml import Task
    from clearml.backend_api.session import Session
    task = Task.get_task(task_id=task_id)
    task.reload()
    metadata = task.data.to_dict()
    response = Session().send_request('events', 'get_task_log', json={
        'task': task_id, 'batch_size': 1000, 'order': 'desc'})
    response.raise_for_status()
    body = response.json()
    assert body['meta']['result_code'] == 200
    observed = dt.datetime.now(TZ)
    raw = {'at': observed.isoformat(), 'task_id': task_id, 'status': str(task.status),
        'platform_started': str(metadata.get('started')), 'last_worker': metadata.get('last_worker'),
        'last_update': str(metadata.get('last_update')), 'status_message': metadata.get('status_message'),
        'artifacts': {k: {'bytes': v.size, 'sha256': v.hash} for k, v in task.artifacts.items()},
        'recent_logs': body['data'], 'read_only': True, 'complete_log_readback': False}
    prefix = P / ('attempt-observation-' + observed.strftime('%Y%m%dT%H%M%S%f'))
    raw_path = prefix.with_suffix('.raw.json')
    with raw_path.open('x') as stream:
        json.dump(raw, stream, ensure_ascii=False, indent=2, default=str)
        stream.write('\n')
    result = {k: v for k, v in raw.items() if k != 'recent_logs'}
    result.update(sequences=summarize(body['data'].get('events', [])),
        raw_path=str(raw_path), raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        scientific_acceptance=False, absent_recent_sequence_is_not_proof_of_absence=True)
    add_source_phase_denominators(result)
    out = prefix.with_suffix('.summary.json')
    with out.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, default=str)
        stream.write('\n')
    print(json.dumps({'summary': str(out), 'task_id': task_id, 'status': str(task.status),
        'sequences': result['sequences']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
