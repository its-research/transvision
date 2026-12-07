"""Mac SDK/orchestration/opaque transfer only. Requires a specific human grant."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

P = Path(__file__).absolute().parent
REMOTE = '/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-metadata-reader-preparation-20261103'
DEST = Path('/Volumes/Data/test/recover-before-fuse/teacher2027-mainforest-metadata-source-readback-20261103')
NAMES = ('read_metadata_once.py', 'verify_registered_attempt_archive.py', 'check_metadata_reader.py')
PREPARE = r'''
import sys,json,base64,hashlib,ast,subprocess
from pathlib import Path
if sys.flags.optimize:
 raise RuntimeError('Original assertion-based member verification requires optimization disabled')
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-metadata-reader-preparation-20261103')
assert set(p['files'])=={'read_metadata_once.py','verify_registered_attempt_archive.py','check_metadata_reader.py'}
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
root.mkdir();pins={}
for name,encoded in p['files'].items():
 raw=base64.b64decode(encoded,validate=True);assert 0<len(raw)<128*1024
 path=root/name;path.open('xb').write(raw);assert path.read_bytes()==raw
 pins[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()};ast.parse(raw,filename=name)
assert pins['verify_registered_attempt_archive.py']['sha256']=='e95fb32715801ecc0acea749b40abc461cc7e53d23491ff009d8033a8539e7fd'
r=subprocess.run([sys.executable,'-B',str(root/'check_metadata_reader.py')],cwd=root,capture_output=True,text=True)
(root/'software-controls.json').open('x').write(json.dumps({'exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'sources':pins},indent=2)+'\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);assert v['original_archive_member_verifier_synthetic_passed'] is True
for name,pin in pins.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==pin['sha256']
print(json.dumps({'source_pins':pins,'controls':v,'real_HTTP_or_Task_or_model_or_event_executed':False}))
'''
EXECUTE = r'''
import sys,json,hashlib,runpy
from pathlib import Path
if sys.flags.optimize:
 raise RuntimeError('Original assertion-based member verification requires optimization disabled')
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-metadata-reader-preparation-20261103')
for name,pin in p['source_pins'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==pin['sha256']
sys.path.insert(0,str(root));module=runpy.run_path(str(root/'read_metadata_once.py'),run_name='approved_metadata_once')
module['main'](p['request'])
'''


def ssh(code, value):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                           'lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],
                          input=json.dumps(value),capture_output=True,text=True)


def main():
    import sys
    if sys.flags.optimize:
        raise RuntimeError('Source and authority assertions must execute')
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    grant=json.loads(args.authorization.read_bytes())
    assert grant['approved'] is True and grant['scope']=='teacher2027_metadata_source_readback_once'
    assert grant['source_task']=='abaf7070a8ac4a5597dfedf88f7c8806'
    assert type(grant['maximum_attempts']) is int and grant['maximum_attempts']==1
    assert grant['automatic_retry'] is False
    assert not DEST.exists() and not any(q.is_symlink() for q in (DEST,*DEST.parents))
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.get_task(task_id=grant['source_task']);task.reload()
    assert str(task.status)=='completed'
    specs={name:dict(url=task.artifacts[name].url,bytes=task.artifacts[name].size,
                    sha256=task.artifacts[name].hash)
           for name in ('attempt-preservation','attempt-preservation-readback')}
    DEST.mkdir()
    (DEST/'authorization.json').write_text(json.dumps(grant,indent=2)+'\n')
    prepared=ssh(PREPARE,dict(files={name:base64.b64encode((P/name).read_bytes()).decode() for name in NAMES}))
    (DEST/'preparation-execution.json').write_text(json.dumps(dict(exit=prepared.returncode,stdout=prepared.stdout,stderr=prepared.stderr),indent=2)+'\n')
    assert prepared.returncode==0,'Software preparation failed: preserve, no automatic execution'
    proof=json.loads(prepared.stdout)
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    assert set(headers)<={'Authorization','Accept-Encoding'}
    request=dict(authorization=grant,source_task=task.id,source_status=str(task.status),
                 artifacts=specs,headers=headers)
    executed=ssh(EXECUTE,dict(source_pins=proof['source_pins'],request=request))
    (DEST/'readback-execution.json').write_text(json.dumps(dict(exit=executed.returncode,stderr=executed.stderr),indent=2)+'\n')
    assert executed.returncode==0,'Metadata attempt failed: preserve, no automatic retry'
    envelope=json.loads(executed.stdout)
    result=DEST/'metadata-source-index.json'
    result.write_bytes(base64.b64decode(envelope['result_base64'],validate=True))
    task.reload()
    current={name:dict(url=task.artifacts[name].url,bytes=task.artifacts[name].size,
                      sha256=task.artifacts[name].hash) for name in specs}
    assert str(task.status)=='completed' and current==specs
    # Hash both the remote original and saved bytes on112, never on Mac.
    verify=r'''
import sys,json,base64,hashlib
from pathlib import Path
p=json.load(sys.stdin);saved=base64.b64decode(p['saved'],validate=True)
remote=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/teacher2027-mainforest-metadata-source-readback-once-20261103/result.json').read_bytes()
assert saved==remote and hashlib.sha256(saved).hexdigest()==p['expected_sha256']
print(json.dumps({'saved_report_SHA256':hashlib.sha256(saved).hexdigest(),'remote_result_SHA256':hashlib.sha256(remote).hexdigest(),'saved_report_bytes_equal_remote':True,'registered_artifacts_unchanged':p['registration_unchanged'],'teacher_prerequisite_qualified':False}))
'''
    verified=ssh(verify,dict(saved=base64.b64encode(result.read_bytes()).decode(),
                           expected_sha256=envelope['sha256'],registration_unchanged=True))
    assert verified.returncode==0,'Saved result verification failed; no retry'
    (DEST/'saved-result-check-on112.json').write_text(verified.stdout+'\n')
    print(verified.stdout)


if __name__=='__main__':
    main()
