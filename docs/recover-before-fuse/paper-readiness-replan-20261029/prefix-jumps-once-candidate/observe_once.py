"""One bounded read of the existing structural-parse control, no launches."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent


def ref(path):
    path = Path(path); data = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    now = dt.datetime.now().astimezone()
    launch_path = HERE / 'actual-full0078-control-launch.json'
    launch = json.loads(launch_path.read_bytes())
    for key in ['attempt', 'contract', 'entry', 'collector']:
        assert ref(launch[key]['path']) == launch[key]
    folder = Path(launch['output_directory'])
    attempt = json.loads((folder / 'attempt.json').read_bytes())
    progress_path = HERE / 'full0078-control-progress-20261029T1228.log'
    text = progress_path.read_bytes(); rows = []
    for line in text.splitlines():
        try: row = json.loads(line)
        except json.JSONDecodeError: continue
        if isinstance(row, dict) and 'labels_checked' in row: rows.append(row)
    latest = rows[-1] if rows else None
    state = 'running_control'; result = terminal = independent = failure = None
    if (folder / 'candidate-result.json').exists():
        result = json.loads((folder / 'candidate-result.json').read_bytes())
    if (folder / 'failure.json').exists():
        failure = ref(folder / 'failure.json'); state = 'failed_preserved_no_retry'
    if (folder / 'exit.json').exists():
        terminal = json.loads((folder / 'exit.json').read_bytes())
        state = 'completed_control_pending_independent_readback'
    if (folder / 'independent-readback.json').exists():
        independent = ref(folder / 'independent-readback.json')
        state = 'complete0078_exact_not0010qualification'
    ps = subprocess.run(['ps', '-p', str(launch['PID']), '-o', 'pid=,etime=,time=,rss=,comm='], capture_output=True, text=True)
    start = dt.datetime.fromisoformat(attempt['at'])
    end = dt.datetime.fromisoformat(terminal['at']) if terminal else now
    observed = dict(at=now.isoformat(), state=state, launch=ref(launch_path),
                    session_id=launch['session_id'], PID=launch['PID'],
                    attempt_start=attempt['at'], numeric_start=launch['numeric_started_at'],
                    attempt_wall_seconds=(end-start).total_seconds(), latest_label_record=latest,
                    numeric_wall_seconds=result['wall_seconds'] if result else (end-dt.datetime.fromisoformat(launch['numeric_started_at'])).total_seconds(),
                    numeric_CPU_seconds=result['CPU_seconds'] if result else latest.get('CPU_seconds') if latest else None,
                    numeric_CPU_evidence_time=result['at'] if result else latest['at'] if latest else None,
                    local_ps_observation=ps.stdout.strip(), local_ps_exit=ps.returncode,
                    progress_snapshot_bytes=len(text), progress_snapshot_SHA=hashlib.sha256(text).hexdigest(),
                    result=ref(folder/'candidate-result.json') if result else None,
                    terminal=terminal, independent_readback=independent, failure=failure,
                    new_qualified_teacher_sequences=0, original0010_retry_launched=False,
                    no_production_tasks_modified=True, ETA=None)
    target = HERE / ('control-observation-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
    with target.open('x') as f: json.dump(observed, f, indent=2); f.write('\n')
    (HERE/'latest-control-observation.json').write_text(json.dumps(ref(target), indent=2)+'\n')
    print(json.dumps(dict(observation=ref(target), state=state, attempt_wall_seconds=observed['attempt_wall_seconds'], latest=latest, independent_readback=independent)))


if __name__ == '__main__': main()
