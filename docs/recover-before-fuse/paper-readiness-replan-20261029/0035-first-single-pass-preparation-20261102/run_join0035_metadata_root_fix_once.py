"""Transport collected evidence; source and report join runs only on112."""
from pathlib import Path
import base64
import datetime
import json
import shlex
import subprocess
from clearml import Task

P = Path(__file__).absolute().parent.parent
D = P / 'blanket-approved-remote-dispatch-20261101'
COLLECTION = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-first0035-terminal-collection-20261102')
REMOTE = r'''
from pathlib import Path
import json,sys,base64,hashlib,importlib.util,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0035-canonical-join-metadata-root-fix-preparation-20261102')
path=root/'join0035_metadata_root_fix.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='9f61b59afb95ffd5ac53adc7c703c01e062f7d3e480234fe3ae3f578b13b7784'
controls=json.loads((Path('/home/lbin/rbf0035-canonical-source-gate-preparation-20261102')/'source-protocol-controls.json').read_bytes())
assert controls['source_SHA256']=='cf98eb2f088b3ff52e653636249ce5eb2c84b017489b82070e4255a3d924019e'
assert len(controls['negative_controls'])==19 and controls['original_source_protocol_other_statements_AST_identical'] is True
with (root/'final-join-start.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),numeric_or_model_reexecuted=False),f)
try:
 sys.dont_write_bytecode=True
 spec=importlib.util.spec_from_file_location('qualified_canonical_join',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 result=m.join(p)
 raw=(json.dumps(result,indent=2)+'\n').encode()
 with (root/'complete-source-numeric-factor-join.json').open('xb') as f:f.write(raw)
 print(json.dumps(dict(raw=base64.b64encode(raw).decode(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),remote_path=str(root/'complete-source-numeric-factor-join.json'))))
except BaseException as exc:
 with (root/'final-join-failure-preserved.json').open('x') as f:json.dump(dict(error_type=type(exc).__name__,error=str(exc),numeric_or_model_reexecuted=False),f)
 raise
'''


def call(code, payload, timeout):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                           'python3 -B -c '+shlex.quote(code)], input=json.dumps(payload),
                          capture_output=True,text=True,timeout=timeout)


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);args=ap.parse_args()
    g=json.loads(args.authorization.read_bytes())
    assert g['approved'] is True and g['scope']=='original1337_0035_canonical_source_metadata_root_fix_once'
    assert g['join_SHA256']=='9f61b59afb95ffd5ac53adc7c703c01e062f7d3e480234fe3ae3f578b13b7784'
    assert type(g['maximum_attempts']) is int and g['maximum_attempts']==1 and g['automatic_retry'] is False
    assert g['numeric_or_model_reexecution_allowed'] is False
    output = P / '0035-canonical-final-join-metadata-root-fix-20261102'
    assert not output.exists()
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    a = task.artifacts['replay-rank1']
    registration = dict(source_task=task.id,status=str(task.status),artifact='replay-rank1',
                        bytes=a.size,sha256=a.hash,url=a.url,
                        observed_at=datetime.datetime.now().astimezone().isoformat())
    inventory = json.loads((COLLECTION/'remote-inventory-and-payload.json').read_bytes())
    saved = json.loads((COLLECTION/'saved-small-files-remote-SHA.json').read_bytes())
    payload = dict(grant=base64.b64encode((D/'future17-source-per-rank-explicit-authorization.json').read_bytes()).decode(),
                   source_completion=base64.b64encode((P/'canonical-source-rank1-first-once-20261101/complete-source-only.json').read_bytes()).decode(),
                   current_registration=registration, original_collector_stage=inventory['remote_collector_source_stage'],
                   saved_transport_proof=base64.b64encode((COLLECTION/'saved-small-files-remote-SHA.json').read_bytes()).decode(),
                   saved_files={n:base64.b64encode((COLLECTION/'readback'/n).read_bytes()).decode() for n in saved['files']})
    output.mkdir()
    r = call(REMOTE, payload, 240)
    with (output/'execution.json').open('x') as f:
        json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode == 0, r.stderr
    response = json.loads(r.stdout)
    destination = output/'complete-source-numeric-factor-join.json'
    with destination.open('xb') as f:
        f.write(base64.b64decode(response['raw'],validate=True))
    verify = "import json,sys,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p['raw'],validate=True);assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'];print(json.dumps(dict(all_saved_bytes_SHA_verified_on112=True,bytes=len(b),sha256=p['sha256'])))"
    response['raw'] = base64.b64encode(destination.read_bytes()).decode()
    v = call(verify,response,45)
    assert v.returncode == 0, v.stderr
    with (output/'complete-saved-SHA-readback.json').open('x') as f:
        f.write(v.stdout+'\n')
    print(json.dumps(dict(output=str(destination),saved_SHA_readback=json.loads(v.stdout),
                         cohort_index_advanced=False,full46_accepted=False)))


if __name__ == '__main__':
    main()
