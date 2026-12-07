"""Read the existing source-stream PID, CPU and counters once; no mutations."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess

P = Path(__file__).resolve().parent
REMOTE = r'''
from pathlib import Path
import hashlib,json,os,time
root=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225')
supervisor=json.loads((root/'source-stream-supervisor.json').read_text());pid=supervisor['source_supervisor_PID']
proc=Path('/proc')/str(pid);terminal=root/'source-stream-supervisor-terminal.json'
state=None;cpu=None;identity=False
if proc.exists():
 stat=(proc/'stat').read_text();fields=stat[stat.rfind(')')+2:].split();state=fields[0];cpu=(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
 identity=str(root).encode() in (proc/'cmdline').read_bytes()
log=root/'source-stream-progress.log';lines=log.read_text().splitlines() if log.exists() else []
progress=[]
for line in lines[-4:]:
 try:progress.append(json.loads(line))
 except ValueError:progress.append({'unparsed_line_omitted':True})
pending=root/'selected0084/stream-verified-pending-registered-recheck.json'
print(json.dumps({'at':time.time(),'source_PID':pid,'process_state':state,'PID_root_identity_passed':identity,'CPU_seconds':cpu,'last_progress':progress,'terminal':json.loads(terminal.read_text()) if terminal.exists() else None,'full_stream_receipt_available':pending.exists(),'registered_after_stream_recheck_complete':False,'numeric_execution':False,'process_modified':False}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    assert a.output.is_absolute() and not a.output.exists()
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
                       capture_output=True, text=True)
    assert r.returncode == 0, 'Observation unavailable; do not infer terminal or restart'
    value = json.loads(r.stdout)
    value['SSH_observed_exit_code'] = r.returncode
    value['observer_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value))


if __name__ == '__main__':
    main()
