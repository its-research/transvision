"""Observe the existing source PID, then collect its seven original files once.

No source launch, numerical computation, retry, deletion, or recurring automation.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
OUT = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-rank4-sequence0077-source-four-lane-readback-20261028T0320')
COLLECTOR_SHA = '72fce1ad7c146acfd5fce919701f61f0cef9ec87519d6706b9dac8d03d9cbd15'
QUERY = r'''
from pathlib import Path
import json,time
root=Path('/home/lbin/rbf-teacher1337-rank4-sequence0077-source-stream-20261028T0320')
supervisor=json.loads((root/'source-stream-supervisor.json').read_text())
pid=supervisor['source_supervisor_PID'];assert pid==84556
terminal=root/'source-stream-supervisor-terminal.json'
proc=Path('/proc')/str(pid)
identity=proc.exists() and str(root).encode() in (proc/'cmdline').read_bytes()
print(json.dumps({'at':time.time(),'source_PID':pid,'PID_root_identity_passed':identity,'terminal':json.loads(terminal.read_text()) if terminal.exists() else None,'source_restarted':False}))
'''


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    collector = P / 'collect_rank4_sequence0077_source_four_lanes_once.py'
    assert hashlib.sha256(collector.read_bytes()).hexdigest() == COLLECTOR_SHA
    assert not OUT.exists()
    save(P / 'complete-rank4-sequence0077-source-readback-once.json', {
        'at': datetime.datetime.now().astimezone().isoformat(), 'PID': os.getpid(),
        'source_PID': 84556, 'collector_sha256': COLLECTOR_SHA, 'output': str(OUT),
        'source_restarted': False, 'numeric_execution': False, 'automatic_retry': False})
    while True:
        try:
            result = subprocess.run([
                'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(QUERY)],
                capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            print(json.dumps({'phase': 'same_source_observation_timed_out',
                              'source_restarted': False}), flush=True)
            time.sleep(60)
            continue
        if result.returncode:
            # An unavailable observation never means the source has exited.
            print(json.dumps({'phase': 'observation_unavailable',
                              'source_restarted': False}), flush=True)
            time.sleep(60)
            continue
        observed = json.loads(result.stdout)
        print(json.dumps(observed), flush=True)
        if observed['terminal'] is not None:
            break
        if not observed['PID_root_identity_passed']:
            save(P / 'source-observation-identity-unavailable.json', observed)
            raise RuntimeError('Source identity unavailable; do not restart or collect')
        time.sleep(60)
    assert hashlib.sha256(collector.read_bytes()).hexdigest() == COLLECTOR_SHA
    # The collector retains a failed source terminal without transferring payload.
    result = subprocess.run([sys.executable, '-u', str(collector), '--output', str(OUT)])
    terminal = {'at': datetime.datetime.now().astimezone().isoformat(),
                'observed_collector_exit_code': result.returncode,
                'output': str(OUT), 'source_restarted': False,
                'numeric_execution': False, 'automatic_retry': False}
    save(P / 'complete-rank4-sequence0077-source-readback-observed-exit.json', terminal)
    print(json.dumps(terminal), flush=True)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
