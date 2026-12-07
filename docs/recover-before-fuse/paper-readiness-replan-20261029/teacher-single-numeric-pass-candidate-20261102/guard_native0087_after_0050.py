"""Enforce approved predecessor preservation before unchanged qualification launch.

Mac only orchestrates/transports bytes; Linux verifies SHA. No automatic retries.
Failed0050 requires complete failure-preservation review, never a restart here.
"""
from pathlib import Path
import argparse,base64,json,shlex,subprocess,sys
HERE=Path(__file__).absolute().parent
COLLECTION=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-first0050-terminal-collection-20261102')
OBSERVE=r'''
import json,subprocess
x=json.loads(subprocess.check_output(['docker','inspect','226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1'],text=True))[0]
assert x['Id']=='226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1'
assert x['State']['StartedAt']=='2026-11-02T02:05:14.816563216Z' and x['RestartCount']==0
print(json.dumps(x['State']))
'''
VERIFY=r'''
import base64,hashlib,json,sys
p=json.load(sys.stdin)
assert hashlib.sha256(base64.b64decode(p['controller'],validate=True)).hexdigest()=='4430837bd79c38e71b23c795e387336ce0e933d3b5d127a6a52425d1a973e604'
assert hashlib.sha256(base64.b64decode(p['grant'],validate=True)).hexdigest()=='b4ff96e8f84378bffc75c1e4dfaefc84fc89df2ba48d6b408e3e8936005e4a36'
inventory=p['inventory'];saved=p['saved'];proof=p['proof']
assert inventory['kind']=='original0050_remote_terminal_inventory_only'
assert inventory['container_identity']['Id']=='226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1'
assert inventory['state']['StartedAt']=='2026-11-02T02:05:14.816563216Z'
assert inventory['state']['Status']=='exited' and inventory['state']['ExitCode']==0
assert inventory['all_manifest_members_current_SHA_passed'] is True
assert saved['saved_small_files_streamed_back_to112_SHA_passed'] is True
assert set(saved['files'])==set(inventory['files'])==set(p['saved_bytes'])
for name,item in saved['files'].items():
 raw=base64.b64decode(p['saved_bytes'][name],validate=True)
 original=inventory['files'][name]
 assert item['bytes']==original['bytes']==len(raw)
 assert item['sha256']==original['sha256']==hashlib.sha256(raw).hexdigest()
assert proof['sequence']=='0050'
for key in ('all_saved_small_outputs_remote_SHA_passed','all_manifest_members_and_original_gzip_remote_SHA_passed','registered_original_archive_size_SHA_refreshed'):
 assert proof[key] is True
assert proof['model_or_oracle_reexecuted'] is False
print(json.dumps(dict(predecessor_terminal_and_saved_small_bytes_verified=True,
 original_numeric_oracles_not_reexecuted=True,source7_final_qualification_not_inferred=True)))
'''
def call(code,payload=None):
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(code)],input=None if payload is None else json.dumps(payload),
        capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['check','launch']);a=ap.parse_args()
    state=call(OBSERVE)
    if state['Running']:
        print(json.dumps(dict(held=True,reason='0050_still_running',state=state,
            native0087_authorization_consumed=False,new_launch_attempts=0)));return
    if state['Status']!='exited' or state['ExitCode']!=0:
        print(json.dumps(dict(held=True,reason='0050_requires_complete_failure_preservation_review',
            state=state,native0087_authorization_consumed=False,new_launch_attempts=0)));return
    names=['remote-inventory-and-payload.json','saved-small-files-remote-SHA.json',
        'terminal-outputs-complete-source-seven-pending.json']
    if not all((COLLECTION/name).is_file() for name in names):
        print(json.dumps(dict(held=True,reason='0050_complete_preservation_not_ready',
            native0087_authorization_consumed=False,new_launch_attempts=0)));return
    inventory,saved,proof=[json.loads((COLLECTION/name).read_bytes()) for name in names]
    controller=HERE/'control_native0087_qualification_on112_once.py'
    grant=HERE/'approved-native0087-full-entry-once.json';saved_bytes={}
    for name in saved['files']:
        relative=Path(name);assert not relative.is_absolute() and '..' not in relative.parts
        path=COLLECTION/'readback'/relative
        assert not any(p.is_symlink() for p in (path,*path.parents))
        saved_bytes[name]=base64.b64encode(path.read_bytes()).decode()
    verified=call(VERIFY,dict(inventory=inventory,saved=saved,proof=proof,saved_bytes=saved_bytes,
        controller=base64.b64encode(controller.read_bytes()).decode(),
        grant=base64.b64encode(grant.read_bytes()).decode()))
    assert call(OBSERVE)==state
    if a.mode=='check':
        print(json.dumps(dict(predecessor=verified,next='fresh_idle112_resource_admission',
            native0087_authorization_consumed=False,new_launch_attempts=0)));return
    subprocess.run([sys.executable,str(controller),'launch','--authorization',str(grant)],check=True)
if __name__=='__main__':main()
