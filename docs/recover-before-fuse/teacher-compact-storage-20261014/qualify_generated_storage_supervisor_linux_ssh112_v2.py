"""Correct synthetic per-case file layout; generated production code unchanged."""
import base64
import hashlib
import json
import shlex
import subprocess
import qualify_generated_storage_supervisor_linux_ssh112 as baseline

if __name__ == '__main__':
    c = baseline.candidate
    c.verify_contract(json.loads(c.CONTRACT.read_bytes()))
    out = c.HERE/'generated-storage-supervisor-linux-launch-v2-20261015.json'
    assert not out.exists()
    files = {name:(c.HERE/name).read_bytes() for name in (
        'guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py')}
    files['generated-supervisor.py'] = c.programs()[1].encode()
    harness = baseline.HARNESS
    anchor = " (root/'job.py').write_text(job)"
    assert harness.count(anchor)==1
    harness = harness.replace(anchor,anchor+"\n (root/'exact_container_wall_guard.py').write_bytes((r/'exact_container_wall_guard.py').read_bytes())")
    compile(harness,'synthetic_generated_supervisor_v2','exec')
    files['harness.py'] = harness.encode()
    deploy = baseline.lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 0 not in occupied').replace('CPU2 task','CPU0 task')
    value = {'root':'/home/lbin/rbf-generated-storage-supervisor-controls-v2-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),
        capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'real_inputs_mounted':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
