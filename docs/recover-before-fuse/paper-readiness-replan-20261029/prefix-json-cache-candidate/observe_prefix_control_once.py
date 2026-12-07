"""Bounded local observation of the existing first parser control; no launches."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import subprocess

HERE=Path(__file__).resolve().parent


def ref(path):
    path=Path(path);data=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def main():
    now=dt.datetime.now().astimezone()
    launch=json.loads((HERE/'actual-full0078-control-launch.json').read_bytes())
    for key in ['attempt','preflight','entry','contract','synthetic_controls','collector']:
        assert ref(launch[key]['path'])==launch[key],key
    folder=Path(launch['output'])
    text=Path(launch['progress_log']).read_bytes();rows=[]
    for line in text.splitlines():
        try:obj=json.loads(line)
        except json.JSONDecodeError:continue
        if isinstance(obj,dict):rows.append(obj)
    by_count=[v for v in rows if 'labels_checked' in v]
    state='running_control';result=terminal=independent=failure=None
    if (folder/'candidate-result.json').exists():result=json.loads((folder/'candidate-result.json').read_bytes())
    if (folder/'failure.json').exists():
        state='failed_preserved_no_retry';failure=ref(folder/'failure.json')
    if (folder/'exit.json').exists():
        terminal=json.loads((folder/'exit.json').read_bytes());state='completed_control_pending_independent_readback'
    if (folder/'independent-readback.json').exists():
        independent=ref(folder/'independent-readback.json');state='complete0078_control_exact_not0010qualification'
    ps=subprocess.run(['ps','-p',str(launch['PID']),'-o','pid=,etime=,time=,comm='],capture_output=True,text=True)
    latest=by_count[-1] if by_count else None
    start=dt.datetime.fromisoformat(launch['attempt_start'])
    end=dt.datetime.fromisoformat(terminal['at']) if terminal else now
    numeric_start=dt.datetime.fromisoformat(launch['numeric_start'])
    observation=dict(at=now.isoformat(),state=state,launch=ref(HERE/'actual-full0078-control-launch.json'),
                     session_id=launch['exec_session_id'],PID=launch['PID'],attempt_start=launch['attempt_start'],
                     numeric_start=launch['numeric_start'],attempt_wall_seconds=(end-start).total_seconds(),
                     numeric_wall_seconds=result['wall_seconds'] if result else (end-numeric_start).total_seconds(),
                     latest_label_record=latest,numeric_CPU_seconds=result['CPU_seconds'] if result else latest.get('CPU_seconds') if latest else None,
                     numeric_CPU_evidence_time=result['at'] if result else latest['at'] if latest else None,
                     local_process_observation=ps.stdout.strip(),local_process_ps_exit=ps.returncode,
                     progress_log_snapshot_bytes=len(text),progress_log_snapshot_SHA=hashlib.sha256(text).hexdigest(),
                     terminal=terminal,result=ref(folder/'candidate-result.json') if result else None,
                     independent_readback=independent,failure=failure,new_qualified_teacher_sequences=0,
                     original0010_new_retry_launched=False,no_other_running_tasks_modified=True,ETA=None)
    target=HERE/('control-observation-'+now.strftime('%Y%m%dT%H%M%S')+'.json')
    with target.open('x') as f:json.dump(observation,f,indent=2,ensure_ascii=False);f.write('\n')
    pointer=HERE/'latest-control-observation.json'
    with pointer.open('w') as f:json.dump(ref(target),f,indent=2);f.write('\n')
    print(json.dumps({'observation':ref(target),'state':state,'attempt_wall_seconds':observation['attempt_wall_seconds'],
                      'latest':latest,'independent_readback':independent},ensure_ascii=False))


if __name__=='__main__':main()
