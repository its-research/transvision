"""Second synthetic entry control; preserve v1 pre-launch lookup failure."""
import base64
import hashlib
import json
import shlex
import subprocess
import qualify_guard_first_supervisor_linux_ssh112 as baseline

if __name__ == '__main__':
    out = baseline.HERE/'guard-first-supervisor-linux-launch-v2-20261015.json'
    assert not out.exists()
    files = {name: (baseline.HERE/name).read_bytes() for name in (
        'guard_first_container_supervisor_candidate.py', 'exact_container_wall_guard.py')}
    files['harness.py'] = baseline.HARNESS.encode()
    value = {'root': '/home/lbin/rbf-guard-first-supervisor-controls-v2-20261015',
        'files': {name: {'data': base64.b64encode(raw).decode(),
        'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(baseline.DEPLOY)],
        input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'real_inputs_mounted':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
