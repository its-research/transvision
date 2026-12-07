"""Wait for the existing full source stream, collect it once, then exit."""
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
OUT = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-rank5-sequence0078-source-readback-20261028T0042')
QUERY = "from pathlib import Path;import json;p=Path('/home/lbin/rbf-teacher1337-rank5-sequence0078-source-stream-20261028T0035/source-stream-supervisor-terminal.json');print(json.dumps({'terminal_available':p.exists()}))"


def main():
    collector = P / 'collect_rank5_sequence0078_source_once.py'
    source_sha = hashlib.sha256(collector.read_bytes()).hexdigest()
    assert not OUT.exists()
    claim = P / 'complete-rank5-sequence0078-source-readback-once.json'
    with claim.open('x') as f:
        json.dump({'at':datetime.datetime.now().astimezone().isoformat(),
                   'PID':os.getpid(),'collector_sha256':source_sha,'output':str(OUT),
                   'source_process_restarted':False,'numeric_execution':False}, f, indent=2)
        f.write('\n')
    while True:
        r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                            'lbin@10.100.35.112','python3 -c '+shlex.quote(QUERY)],
                           capture_output=True, text=True)
        at = datetime.datetime.now().astimezone().isoformat()
        if r.returncode:
            print(json.dumps({'at':at,'phase':'read_only_terminal_observation_unavailable',
                              'source_not_restarted':True}), flush=True)
            time.sleep(60)
            continue
        if json.loads(r.stdout)['terminal_available']:
            break
        print(json.dumps({'at':at,'phase':'waiting_same_rank5_source_stream',
                          'source_supervisor_PID':63062,'numeric_execution':False}), flush=True)
        time.sleep(60)
    assert hashlib.sha256(collector.read_bytes()).hexdigest() == source_sha
    r = subprocess.run([sys.executable,'-u',str(collector),'--output',str(OUT)])
    terminal = {'at':datetime.datetime.now().astimezone().isoformat(),
                'observed_collector_exit_code':r.returncode,
                'source_not_restarted':True,'automatic_retry':False,
                'numeric_execution':False,'output':str(OUT)}
    with (P / 'complete-rank5-sequence0078-source-readback-observed-exit.json').open('x') as f:
        json.dump(terminal, f, indent=2)
        f.write('\n')
    print(json.dumps(terminal), flush=True)
    raise SystemExit(r.returncode)


if __name__ == '__main__':
    main()
