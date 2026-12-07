"""Explicit-grant launcher and bounded SHA collector. No Mac hashing/computation."""
from pathlib import Path
import argparse
import base64
import json
import shlex
import subprocess

HERE=Path(__file__).absolute().parent
ENTRY_SHA='ed6fb3ab26a711e06d279b553a2ac99d97b3f313700caaa11049369608211135'
REMOTE=r'''
from pathlib import Path
import base64,hashlib,json,subprocess,sys,shutil,time
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101')
old=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
cid='6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1'
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
def digest(raw):return hashlib.sha256(raw).hexdigest()
def save(name,value):
 with (root/name).open('x') as f:json.dump(value,f,indent=2)
x=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert x['Id']==cid and x['Image']==image and x['RestartCount']==0
assert x['State']['Status']=='exited' and x['State']['ExitCode']==1 and not x['State']['OOMKilled']
assert x['State']['StartedAt']=='2026-10-31T17:27:37.328963459Z' and x['State']['FinishedAt']=='2026-10-31T21:11:01.970633007Z'
if p['mode']=='launch':
 entry=p['entry'].encode();assert digest(entry)==p['entry_SHA']
 ns={'__name__':'authorization_validation_only'};exec(compile(entry,'factor_only.py','exec'),ns)
 grant_raw=p['authorization_text'].encode();assert digest(grant_raw)==p['authorization_SHA']
 ns['validate_grant'](json.loads(grant_raw),p['entry_SHA'])
 active=subprocess.check_output(['docker','ps','--format','{{.ID}}'],text=True).splitlines()
 assert not active,'preserve existing active tasks'
 mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
 assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage(old).free>8*1024**3
 assert not root.exists();root.mkdir();(root/'output').mkdir()
 (root/'factor_only.py').write_bytes(entry);(root/'authorization.json').write_bytes(grant_raw)
 assert ns['sha'](root/'factor_only.py')==p['entry_SHA'] and ns['sha'](root/'authorization.json')==p['authorization_SHA']
 save('launch-request.json',dict(at=time.time(),authorization_SHA=p['authorization_SHA'],automatic_retry=False))
 cmd=['docker','run','--detach','--name',root.name,'--restart=no','--pull=never','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--gpus','all','--workdir=/output']
 accept='/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py'
 schedule='/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json'
 for src,dst,ro in [(root,'/repair',True),(old,'/old',True),(root/'output','/output',False),('/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028','/factor-source',True),('/home/lbin/rbf-teacher-final-model-reference-20261028','/reference',True),(accept,'/accept.py',True),(schedule,'/schedule.json',True)]:
  cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
 cmd+=['--entrypoint=/usr/bin/python3.12',image,'-B','/repair/factor_only.py','--old','/old','--schedule','/schedule.json','--accept-source','/accept.py','--authorization','/repair/authorization.json','--authorization-sha256',p['authorization_SHA'],'--output','/output/verification']
 result=subprocess.run(cmd,capture_output=True,text=True)
 record=dict(actual_docker_launch_exit_code=result.returncode,container_ID=result.stdout.strip(),stderr=result.stderr,command=cmd,original_failed_container=cid,automatic_retry=False,new_resource_caps=False,at=time.time())
 save('launch.json',record);assert result.returncode==0,result.stderr
 print(json.dumps(record));raise SystemExit(0)
assert p['mode']=='collect'
launch=json.loads((root/'launch.json').read_bytes())
y=json.loads(subprocess.check_output(['docker','inspect',launch['container_ID']],text=True))[0]
assert y['Id']==launch['container_ID'] and y['Image']==image and y['RestartCount']==0
assert y['State']['Status']=='exited','same attempt is still live; do not relaunch'
assert not y['State']['OOMKilled']
files={}
for path in sorted(root.rglob('*')):
 assert not path.is_symlink()
 if not path.is_file():continue
 before=path.stat();raw=path.read_bytes();after=path.stat()
 assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 assert len(raw)<=1024**2
 files[str(path.relative_to(root))]=dict(bytes=len(raw),sha256=digest(raw),base64=base64.b64encode(raw).decode())
logs=subprocess.run(['docker','logs',y['Id']],capture_output=True,check=True)
for name,raw in [('stdout.log',logs.stdout),('stderr.log',logs.stderr)]:
 assert len(raw)<=1024**2;files[name]=dict(bytes=len(raw),sha256=digest(raw),base64=base64.b64encode(raw).decode())
print(json.dumps(dict(container={k:y[k] for k in ['Id','Image','State','RestartCount']},files=files,original_attempt_remains_failed=True,source7_transfer_started=False,full_sequence_qualified=False)))
'''
VERIFY=r'''
import sys,json,hashlib,base64
p=json.load(sys.stdin)
for name,spec in p['files'].items():
 raw=base64.b64decode(spec['base64'],validate=True)
 assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
print(json.dumps(dict(all_saved_files_SHA_rechecked_on112=True,files={n:{k:s[k] for k in ['bytes','sha256']} for n,s in p['files'].items()},full_sequence_qualified=False)))
'''

def call(code,payload):
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','collect'])
    ap.add_argument('--authorization',type=Path);ap.add_argument('--authorization-sha256')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not a.output.exists()
    payload=dict(mode=a.mode)
    if a.mode=='launch':
        assert a.authorization and a.authorization_sha256
        payload.update(entry=(HERE/'factor_only.py').read_text(),entry_SHA=ENTRY_SHA,
                       authorization_text=a.authorization.read_text(),authorization_SHA=a.authorization_sha256)
        with (HERE/'launch-local-once-request.json').open('x') as f:
            json.dump(dict(authorization_SHA=a.authorization_sha256,automatic_retry=False),f)
    result=call(REMOTE,payload)
    if a.mode=='launch':
        with a.output.open('x') as f:json.dump(result,f,indent=2)
    else:
        a.output.mkdir()
        with (a.output/'remote-inventory-and-payload.json').open('x') as f:json.dump(result,f,indent=2)
        for name,s in result['files'].items():
            rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
            dest=a.output/'readback'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(base64.b64decode(s['base64'],validate=True))
        saved={'files':{n:dict(bytes=s['bytes'],sha256=s['sha256'],base64=base64.b64encode((a.output/'readback'/n).read_bytes()).decode()) for n,s in result['files'].items()}}
        proof=call(VERIFY,saved)
        with (a.output/'all-saved-files-SHA-readback.json').open('x') as f:json.dump(proof,f,indent=2)
    print(json.dumps(dict(mode=a.mode,output=str(a.output),full_sequence_qualified=False)))
