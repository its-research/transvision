"""One bounded read-only observation; no scheduling, task mutation, or retries."""
import datetime
import json
import subprocess
from pathlib import Path
from clearml.backend_api.session import Session
from clearml import Task

BASE = Path('/Volumes/Data/test/recover-before-fuse')
LOCAL = BASE / 'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027/independent'
TASKS = {'V2V_unit4': '8e05134bd9fa4b3a88b6e0217b803be2', 'teacher3407_numeric': 'cf529ba944c04448bb371e1b45a98a7c'}
FIELDS = {'phase', 'sequence', 'wall_seconds', 'CPU_seconds', 'process_CPU_seconds', 'output_bytes'}

def main():
    session = Session()
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'read_only': True, 'remote': {}}
    for label, task_id in TASKS.items():
        task = Task.get_task(task_id=task_id)
        response = session.send_request('events', 'get_task_log', json={'task': task_id, 'batch_size': 20, 'order': 'desc'})
        response.raise_for_status()
        progress, seen = [], set()
        for event in response.json()['data'].get('events', []):
            for line in event.get('msg', '').splitlines():
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(row, dict) or not row.get('phase'):
                    continue
                key = row.get('phase'), row.get('sequence')
                if key in seen:
                    continue
                seen.add(key)
                progress.append({k: v for k, v in row.items() if k in FIELDS})
        result['remote'][label] = {'id': task_id, 'status': str(task.status), 'worker': getattr(task.data, 'last_worker', None), 'artifacts': list(task.artifacts), 'progress': progress[:4]}
    processes = []
    for line in subprocess.check_output(['ps', '-axo', 'pid,ppid,etime,time,%cpu,command'], text=True).splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and parts[0] == '66103' and 'run_frozen_semantic_check.py' in parts[5] and '--kind fresh_state' in parts[5] and str(LOCAL.parent / 'complete-unit-0003/replay/sequence-0.sqlite') in parts[5]:
            processes.append(dict(zip(['pid', 'ppid', 'elapsed', 'CPU_time', 'CPU_percent'], parts[:5])))
    state_log = LOCAL / 'fresh_state.log'
    last = json.loads(state_log.read_text().splitlines()[-1]) if state_log.exists() else None
    result['local_unit3'] = {'existing_session_id': 42915, 'state_process': processes, 'last_state_progress': last, 'state_report_exists': (LOCAL / 'fresh_state/result.json').exists(), 'six_checks_summary_exists': (LOCAL / 'unit-summary.json').exists(), 'log_only_is_not_liveness': True}
    control = Path(__file__).resolve().parent / 'V2V-fresh-state-query-cache-candidate-20261027'
    started_file = control / 'full-unit0-control-started.json'
    if started_file.exists():
        started = json.loads(started_file.read_bytes())
        active = []
        for line in subprocess.check_output(['ps', '-axo', 'pid,ppid,etime,time,%cpu,rss,command'], text=True).splitlines():
            parts = line.split(None, 6)
            if len(parts) == 7 and parts[0] == str(started['pid']) and str(control / 'run_full_unit0_control_once_resource_v2.py') in parts[6]:
                active.append(dict(zip(['pid', 'ppid', 'elapsed', 'CPU_time', 'CPU_percent', 'RSS_KiB'], parts[:6])))
        log = control / 'full-unit0-control-once.log'
        last = None
        if log.exists():
            for line in reversed(log.read_text().splitlines()[-20:]):
                try:
                    last = json.loads(line)
                    break
                except ValueError:
                    continue
        result['query_cache_full_unit0_control'] = {'existing_session_id': 83508, 'process': active, 'last_log_record': last, 'result_exists': (control / 'full-unit0-control-once/result.json').exists(), 'original_checker_replaced': False, 'scope': 'full340873-state147-event control, not full81 acceptance'}
    qualified = control / 'unit3-qualified-remaining-once'
    qualified_started = qualified / 'fresh_state-started.json'
    current = []
    if qualified_started.exists():
        pid = json.loads(qualified_started.read_bytes())['pid']
        for line in subprocess.check_output(['ps', '-axo', 'pid,ppid,etime,time,%cpu,rss,command'], text=True).splitlines():
            parts = line.split(None, 6)
            if len(parts) == 7 and parts[0] == str(pid) and str(control / 'qualified_query_cache_entry.py') in parts[6]:
                current.append(dict(zip(['pid', 'ppid', 'elapsed', 'CPU_time', 'CPU_percent', 'RSS_KiB'], parts[:6])))
    log = qualified / 'fresh_state.log'
    last = None
    if log.exists():
        for line in reversed(log.read_text().splitlines()[-20:]):
            try:
                last = json.loads(line)
                break
            except ValueError:
                continue
    result['local_unit3_qualified_remaining'] = {'existing_session_id': 89666, 'process': current, 'last_state_progress': last, 'state_report_exists': (qualified / 'fresh_state/result.json').exists(), 'action_report_exists': (qualified / 'conditional_action_search/result.json').exists(), 'summary_exists': (qualified / 'unit-summary.json').exists(), 'terminal_readback_exists': (qualified / 'terminal-readback.json').exists(), 'failure_exists': (qualified / 'failure.json').exists(), 'original_checker_replaced': False}
    return result

if __name__ == '__main__':
    print(json.dumps(main()))
