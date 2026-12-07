"""Read original rank0 on112; return member hashes, never archive/member payloads."""
from pathlib import Path
import argparse
import base64
import copy
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
import urllib.parse
from check_original_batch_source_wire import fixture, archive

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = P/'rank0-via112-original-member-SHA-metadata-only-20261028'
ROOT = '/home/lbin/rbf-teacher1337-rank0-member-SHA-metadata-only-20261028'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
SIZE = 61393088813
SHA = '7531c8bc3a560f6f7fecf4afeff514d9eec88ba42362a68b74b08cd671535233'
NAMES = ('original_source_member_wire','stream_original_archive_selected_sequence_wire',
         'discover_registered_archive_member_SHA')
REMOTE = r'''
from pathlib import Path
import base64,hashlib,io,json,os,shutil,sys,time,types,urllib.parse,urllib.request
p=json.load(sys.stdin);root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher1337-rank0-member-SHA-metadata-only-20261028'
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
assert sys.version_info[:2]==(3,12)
memory={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
assert memory['MemAvailable']>8*1024**3
assert shutil.disk_usage(root.parent).free>8*1024**3+2*1024**2
assert p['inventory']['archive_bytes']==61393088813
assert p['inventory']['archive_sha256']=='7531c8bc3a560f6f7fecf4afeff514d9eec88ba42362a68b74b08cd671535233'
assert set(p['sources'])==set(p['module_order'])
for name in p['module_order']:
 row=p['sources'][name]
 assert hashlib.sha256(row['text'].encode()).hexdigest()==row['sha256']
 m=types.ModuleType(name);m.__file__=str(root/(name+'.py'));sys.modules[name]=m
 exec(compile(row['text'],m.__file__,'exec'),m.__dict__)
control=base64.b64decode(p['generated_control_archive_base64'],validate=True)
assert len(control)<1024**2
probe=sys.modules['discover_registered_archive_member_SHA'].discover(
 io.BytesIO(control),p['generated_control_inventory'])
assert probe['files']==p['generated_control_expected_files']
assert probe['members']==17 and len(probe['files'])==14
admission={'at':time.time(),'MemAvailable':memory['MemAvailable'],
 'disk_free_bytes':shutil.disk_usage(root.parent).free,
 'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
 'new_CPU_RAM_affinity_BLAS_CUDA_limits':False,'GPU_used':False,
 'Linux_generated14_member_SHA_control_passed':True,
 'archive_payload_files_materialized':False,'numeric_execution':False}
if p['preflight_only']:
 print(json.dumps(admission));raise SystemExit(0)
root.mkdir();(root/'resource-and-runtime-admission.json').write_text(json.dumps(admission,indent=2)+'\n')
for name,row in p['sources'].items():(root/(name+'.py')).write_text(row['text'])
(root/'source-inventory-size-binding.json').write_text(json.dumps(p['inventory'],indent=2)+'\n')
(root/'source-code-pins.json').write_text(json.dumps({n:r['sha256'] for n,r in p['sources'].items()},indent=2)+'\n')
print(json.dumps(admission),file=sys.stderr,flush=True)
u=urllib.parse.urlsplit(p['url'])
assert u.scheme=='http' and u.netloc=='10.100.34.118:8081'
assert not u.username and not u.password and not u.query and not u.fragment
headers=dict(p['headers_in_memory'])
assert {k.lower() for k in headers}=={'authorization'}
headers['Accept-Encoding']='identity'
request=urllib.request.Request(p['url'],headers=headers,method='GET')
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),
 sys.modules['stream_original_archive_selected_sequence_wire'].NoRedirect())
code=1
try:
 with opener.open(request,timeout=120) as response:
  assert response.status==200 and response.geturl()==p['url']
  assert int(response.headers['Content-Length'])==p['inventory']['archive_bytes']
  assert response.headers.get('Content-Encoding') in (None,'identity')
  assert response.headers.get('Content-Range') is None
  proof=sys.modules['discover_registered_archive_member_SHA'].discover(response,p['inventory'],
   lambda row:print(json.dumps(dict(row,observed_at=time.time())),file=sys.stderr,flush=True))
 for name,row in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==row['sha256']
 proof['source_code_pins']={n:r['sha256'] for n,r in p['sources'].items()}
 proof['resource_admission']=admission
 proof['archive_or_member_payload_bytes_exported']=0
 proof['credential_values_persisted']=False
 print(json.dumps(proof),flush=True)
 code=0
finally:
 (root/'member-SHA-scanner-terminal.json').write_text(json.dumps({'at':time.time(),
  'observed_exit_code':code,'archive_or_member_payload_bytes_exported':0,
  'archive_payload_files_materialized':False,'numeric_execution':False,
  'automatic_retry':False},indent=2)+'\n')
raise SystemExit(code)
'''


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args()
    controls=P/'registered-archive-member-SHA-discovery-local-controls-20261028.json'
    checks=json.loads(controls.read_bytes());assert checks['checks_passed']==17
    for path,pin in checks['source_code_pins'].items():assert sha(path)==pin
    frozen=BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(frozen)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    old=P.parent/'teacher-storage-candidate-20261014/rank0-live-inventory.json'
    assert sha(old)=='e448faa3ff4912e09e4aa9a6b6ef217eb0ce8e03ac36fe01f958d1624cf8d648'
    wrapper=json.loads(old.read_bytes());assert wrapper['task_id']==TASK and wrapper['returncode']==0
    messages=[json.loads(line) for line in wrapper['stdout'].splitlines()]
    found=[row['result'] for row in messages if row.get('stage')=='inventory_complete'];assert len(found)==1
    inventory=found[0];assert inventory['archive_bytes']==SIZE and inventory['archive_sha256']==SHA
    assert len(inventory['files'])==42 and inventory['members']==49
    sources={n:{'text':(P/(n+'.py')).read_text(),'sha256':sha(P/(n+'.py'))} for n in NAMES}
    generated,control_inventory=archive(fixture(range(2)))
    expected=copy.deepcopy(control_inventory['files'])
    for row in control_inventory['files']:row.pop('sha256')
    payload={'root':ROOT,'sources':sources,'module_order':list(NAMES),'inventory':inventory,
        'preflight_only':True,'generated_control_archive_base64':base64.b64encode(generated).decode(),
        'generated_control_inventory':control_inventory,'generated_control_expected_files':expected}
    task=Task.get_task(task_id=TASK);task.reload();asset=task.artifacts['replay-rank0']
    assert str(task.status)=='completed' and asset.size==SIZE and asset.hash==SHA
    original_url=asset.url
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
        input=json.dumps(payload),capture_output=True,text=True)
    assert r.returncode==0,'Read-only resource/runtime admission failed; source scan not started'
    admission=json.loads(r.stdout)
    if a.preflight_only:
        print(json.dumps({'registered_asset_size_SHA_current':True,'resource_admission':admission,
            'whole_archive_scan_started':False,'archive_or_member_payload_bytes_exported':0,
            'numeric_execution':False}));return
    assert not OUT.exists() and shutil.disk_usage(OUT.parent).free>120*1024**3
    save(P/'rank0-member-SHA-only-via112-local-once.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
        'entry_sha256':sha(Path(__file__)),'source_task':TASK,'rank':0,
        'original_inventory':str(old),'original_inventory_sha256':sha(old),
        'registered_archive_bytes_before':SIZE,'registered_archive_sha256_before':SHA,
        'output':str(OUT),'archive_or_member_payload_bytes_exported':0,
        'numeric_execution':False,'automatic_retry':False})
    OUT.mkdir();save(OUT/'preflight-resource-and-runtime.json',admission)
    payload.update(preflight_only=False,url=original_url.replace('10.100.35.118:8081','10.100.34.118:8081'),
        headers_in_memory=Session().add_auth_headers({}))
    failure=None
    try:
        with (OUT/'computed-metadata-before-exit-and-registration.json').open('x') as stdout, (OUT/'source-progress-and-SSH-stderr.log').open('x') as stderr:
            child=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,text=True)
            save(OUT/'actual-SSH-started.json',{'at':datetime.datetime.now().astimezone().isoformat(),
                'PID':child.pid,'metadata_only':True,'numeric_execution':False})
            child.stdin.write(json.dumps(payload));child.stdin.close()
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    print(json.dumps({'phase':'waiting_same_rank0_member_SHA_scanner',
                        'same_SSH_PID':child.pid,'payload_exported':False,'numeric_execution':False}),flush=True)
        save(OUT/'actual-SSH-observed-exit.json',{'observed_exit_code':code,'automatic_retry':False})
        assert code==0,'Preserve failure; no automatic retry'
        computed=json.loads((OUT/'computed-metadata-before-exit-and-registration.json').read_bytes())
        assert computed['archive_bytes']==SIZE and computed['archive_sha256']==SHA
        assert len(computed['files'])==42 and computed['members']==49
        assert computed['archive_or_member_payload_bytes_exported']==0
        for path,pin in checks['source_code_pins'].items():assert sha(path)==pin
        task.reload();asset=task.artifacts['replay-rank0']
        assert str(task.status)=='completed' and asset.size==SIZE and asset.hash==SHA and asset.url==original_url
        derived=dict(computed);derived.update(rank=0,source_task=TASK,
            whole_archive_registration_before_after_recheck_still_required=False,
            current_registered_artifact_size_SHA_before_after_passed=True)
        target=OUT/'rank0-original-complete-member-SHA-inventory.json';save(target,derived)
        save(OUT/'complete-member-SHA-provenance.json', {
            'at':datetime.datetime.now().astimezone().isoformat(),'source_task':TASK,'rank':0,
            'source_archive_bytes':SIZE,'source_archive_SHA':SHA,'old_inventory':str(old),
            'old_inventory_SHA':sha(old),'new_inventory':str(target),'new_inventory_SHA':sha(target),
            'complete_original_member_count':42,'complete_original_directory_count':7,
            'all6_original_sequences_and42_members_preserved':True,
            'current_platform_before_after_size_SHA_and_URL_unchanged':True,
            'actual_SSH_exit_code':code,'source_code_pins':{str(P/(n+'.py')):r['sha256'] for n,r in sources.items()},
            'archive_or_member_payload_bytes_exported':0,'archive_payload_materialized_by_this_attempt':False,
            'old_Mac_download_not_stopped_or_restarted':True,'numeric_execution':False,
            'teacher_modified':False,'source_deleted':False,'full46_accepted':False,'full_A_K_complete':False})
    except BaseException as error:
        failure={'type':type(error).__name__};raise
    finally:
        save(OUT/'discovery-pipeline-terminal.json',{'at':datetime.datetime.now().astimezone().isoformat(),
            'failure':failure,'numeric_execution':False,'automatic_retry':False,'source_deleted':False})
    print(json.dumps({'rank0_member_SHA_established':42,'output':str(OUT),
        'archive_or_member_payload_bytes_exported':0,'numeric_execution':False}))


if __name__=='__main__':main()
