"""Read only the current cutover tasks and their public CPU4 progress markers."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import hashlib
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML


def main():
    c = ClearML()
    groups = json.loads((ROOT / 'cutover-tasks.json').read_bytes())['batches']
    ids = [tid for group in groups for tid in (group['task'], group['parent'])]
    rows = c._api('tasks.get_all', dict(id=ids, only_fields=['id', 'status', 'status_message', 'last_worker',
        'last_worker_report', 'execution.artifacts']))['tasks']
    tasks = {t['id']: t for t in rows}
    result = dict(at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), groups=[])
    for group in groups:
        t, old = tasks[group['task']], tasks[group['parent']]
        snapshot = dict(label=group['label'], task=t['id'], status=t['status'], worker=t.get('last_worker'),
                        last_worker_report=t.get('last_worker_report'), original_task=old['id'],
                        original_status=old['status'], original_status_message=old.get('status_message'),
                        artifacts=[a['key'] for a in t.get('execution', {}).get('artifacts', [])],
                        original_artifacts=[a['key'] for a in old.get('execution', {}).get('artifacts', [])],
                        units={}, admission=False, bootstrap_dns_errors=0, partial_progress_records=0, errors=[])
        for artifact in t.get('execution', {}).get('artifacts', []):
            if artifact['key'] == 'cpu4-batch-admission':
                raw = c.read_artifact(artifact)
                assert len(raw) == artifact['content_size'] and hashlib.sha256(raw).hexdigest() == artifact['hash']
                admission = json.loads(raw)
                snapshot['admission'] = {k: admission[k] for k in ('worker', 'units', 'available_cpu_slots',
                    'requested_cpu_processes', 'available_memory_bytes', 'required_memory_bytes', 'free_disk_bytes', 'required_disk_bytes')}
        events = c._api('events.get_task_log', dict(task=t['id'], batch_size=10000,
                                                   navigate_earlier=True, order='asc'))['events']
        for event in events:
            for line in event['msg'].splitlines():
                if line.startswith('CPU4_BATCH_ADMISSION '):
                    try:
                        admission = json.loads(line.partition(' ')[2])
                    except ValueError:
                        continue
                    snapshot['admission'] = {k: admission[k] for k in ('worker', 'units', 'available_cpu_slots',
                        'requested_cpu_processes', 'available_memory_bytes', 'required_memory_bytes', 'free_disk_bytes', 'required_disk_bytes')}
                if 'Temporary failure resolving' in line:
                    snapshot['bootstrap_dns_errors'] += 1
                if line.startswith('CPU4_UNIT_PROGRESS '):
                    try:
                        envelope = json.loads(line.partition(' ')[2])
                    except ValueError:
                        # ClearML may split a console line across event chunks.
                        # A partial record is never accepted as PID evidence.
                        snapshot['partial_progress_records'] += 1
                        continue
                    line = envelope['line']
                    if envelope['kind'] == 'fresh_state':
                        try:
                            p = json.loads(line).get('progress', {})
                        except (ValueError, AttributeError):
                            p = {}
                        if 'rank' in p:
                            u = snapshot['units'].setdefault(str(envelope['unit']), {})
                            u[str(p['rank'])] = dict(pid=p['pid'], kind=p['kind'],
                                progress=p.get('progress', {}), cpu_seconds=p.get('cpu_seconds'), wall_seconds=p.get('wall_seconds'))
                if re.match(r'^(RuntimeError|ValueError|AssertionError|FileNotFoundError|ModuleNotFoundError|PermissionError|sqlite3\.[A-Za-z]+):', line):
                    snapshot['errors'].append(line[:1200])
        snapshot['errors'] = snapshot['errors'][-5:]
        result['groups'].append(snapshot)
    workers = c._api('workers.get_all', {})['workers']
    wanted = {group['worker'] for group in groups}
    result['workers'] = [dict(id=w['id'], task=w.get('task', {}).get('id')) for w in workers if w['id'] in wanted]
    (ROOT / 'cutover-status-latest.json').write_text(json.dumps(result, indent=2) + '\n')
    compact = dict(at=result['at'], groups=[])
    for row in result['groups']:
        summary = {k: row[k] for k in ('label', 'task', 'status', 'worker', 'original_status',
            'artifacts', 'admission', 'bootstrap_dns_errors', 'partial_progress_records', 'errors')}
        summary['units'] = {n: dict(pids=sorted({v['pid'] for v in ranks.values()}),
            states_observed=sum(v['progress'].get('states', 0) for v in ranks.values()),
            component_range=[min(v['progress'].get('component', 0) for v in ranks.values()),
                             max(v['progress'].get('component', 0) for v in ranks.values())])
            for n, ranks in row['units'].items()}
        compact['groups'].append(summary)
    print(json.dumps(compact, ensure_ascii=False))


if __name__ == '__main__':
    main()
