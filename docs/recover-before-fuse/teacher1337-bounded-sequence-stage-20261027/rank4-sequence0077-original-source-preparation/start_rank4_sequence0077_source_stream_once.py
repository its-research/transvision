"""First source-only full rank4 stream on112; no numerical or failed-task retry."""
from pathlib import Path
import datetime
import hashlib
import json
import shlex
import subprocess
import urllib.parse

P = Path(__file__).resolve().parent
ROOT = '/home/lbin/rbf-teacher1337-rank4-sequence0077-source-stream-20261028T0320'
REMOTE = r'''
from pathlib import Path
import datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys,time
p=json.load(sys.stdin);root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher1337-rank4-sequence0077-source-stream-20261028T0320'
assert not root.exists() and not root.is_symlink()
prior=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225/source-stream-supervisor-terminal.json')
assert json.loads(prior.read_text())['observed_source_exit_code']==0,'preserve prior active/failed source attempt'
assert not any(x.is_symlink() for x in (root,*root.parents))
active=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
allowed={'rbf-teacher1337-seq0079-original-numeric-20261027','rbf-teacher1337-seq0032-original-numeric-20261027','rbf-teacher1337-seq0047-original-numeric-20261027','rbf-teacher1337-seq0060-original-numeric-20261028'}
assert active<=allowed,'unadmitted active containers; preserve and reassess'
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert mem['MemAvailable']>8*1024**3 and free>3922345299+8*1024**3
assert p['registered_bytes']==67082228644 and p['registered_sha256']=='85fd64d0463f114632ef6b72c934610e9cb23c2fbe2e0fcbe3ad515d91b254be'
assert sum(len(r['text'].encode()) for r in p['files'].values())<2*1024**2
root.mkdir()
for name,row in p['files'].items():
 assert Path(name).name==name
 raw=row['text'].encode();assert hashlib.sha256(raw).hexdigest()==row['sha256']
 with (root/name).open('xb') as f:f.write(raw)
admission={'at':time.time(),'MemAvailable_bytes':mem['MemAvailable'],'disk_free_bytes':free,'selected_payload_bytes':3922345299,'reserve_bytes':8*1024**3,'active_container_names':sorted(active),'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'new_resource_caps_added':False,'GPU_used':False,'numeric_execution':False,'registered_bytes_before':p['registered_bytes'],'registered_sha256_before':p['registered_sha256'],'credentials_persisted':False}
(root/'source-stream-resource-admission.json').write_text(json.dumps(admission,indent=2)+'\n')
pid=os.fork()
if pid:
 receipt={'at':time.time(),'source_supervisor_PID':pid,'remote_root':str(root),'first_full_source_read_started':True,'numeric_execution':False,'automatic_retry':False}
 (root/'source-stream-supervisor.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt),flush=True);sys.exit(0)
os.setsid();fd=os.open('/dev/null',os.O_RDONLY);os.dup2(fd,0);os.close(fd)
fd=os.open(str(root/'source-stream-progress.log'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2);os.close(fd)
exitcode=1
try:
 entry=root/'stream_original_archive_selected_sequence.py'
 assert hashlib.sha256(entry.read_bytes()).hexdigest()==p['files'][entry.name]['sha256']
 spec=importlib.util.spec_from_file_location('pinned_full_original_source_stream',entry);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 inventory=m.json.loads((root/'rank4-original-member-inventory.json').read_bytes())
 assert m.digest(root/'rank4-original-member-inventory.json')==p['files']['rank4-original-member-inventory.json']['sha256']
 def progress(value):print(json.dumps(dict(value,observed_at=time.time())),flush=True)
 result=m.read_original_http_archive(p['url'],p['headers_in_memory'],inventory,'0077',root/'selected0077',8*1024**3,progress)
 assert m.digest(entry)==p['files'][entry.name]['sha256']
 print(json.dumps({'phase':'full_original_source_stream_complete_pending_registered_recheck','complete_archive_bytes':result['complete_archive_bytes'],'selected_payload_bytes':result['selected_payload_bytes'],'numeric_execution':False}),flush=True)
 exitcode=0
except BaseException as error:
 print(json.dumps({'phase':'source_stream_failed_preserved','error_type':type(error).__name__,'automatic_retry':False}),flush=True)
finally:
 (root/'source-stream-supervisor-terminal.json').write_text(json.dumps({'at':time.time(),'observed_source_exit_code':exitcode,'numeric_execution':False,'automatic_retry':False,'credentials_persisted':False,'all_outputs_preserved':True},indent=2)+'\n')
 os._exit(exitcode)
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    candidate = json.loads((P / 'rank4-sequence0077-internal-stream-source-candidate-contract.json').read_bytes())
    checks = json.loads((P / 'original-stream-transport-software-checks.json').read_bytes())
    entry = P / 'stream_original_archive_selected_sequence.py'
    assert checks['checks_passed'] == 13 and checks['candidate_sha256'] == sha(entry)
    assert sha(entry) == 'e252d6b227e95aa528e2ccbfc01559471775f8346b4db90b5949efdfcb58dc12'
    index = Path('/Volumes/Data/test/recover-before-fuse/teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json')
    assert sha(index) == candidate['source_index_sha256']
    inventory_path = Path(candidate['source_inventory']['path'])
    assert sha(inventory_path) == candidate['source_inventory']['sha256']
    inventory = json.loads(inventory_path.read_bytes())
    assert inventory['members'] == 49 and len(inventory['files']) == 42
    selected = [r for r in inventory['files'] if r['name'].startswith('rank-4/0077/')]
    assert selected == candidate['selected_complete_members']
    assert sum(r['bytes'] for r in selected) == 3922345299
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    assert str(task.status) == 'completed'
    artifact = task.artifacts['replay-rank4']
    assert artifact.size == inventory['archive_bytes'] == 67082228644
    assert artifact.hash == inventory['archive_sha256'] == candidate['registered_archive_sha256']
    url = artifact.url.replace('10.100.35.118:8081', '10.100.34.118:8081')
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
    assert not u.username and not u.password and not u.query and not u.fragment
    session = Session()
    headers = session.add_auth_headers({})
    assert headers and {k.lower() for k in headers} == {'authorization'}
    source_contract = dict(candidate,
        at=datetime.datetime.now().astimezone().isoformat(),
        every_archive_member_to_validate=49, every_archive_file_member_to_validate=42, directory_members_to_validate=7,
        all_archive_visible_members_to_validate=49,
        software_prepared=True, software_checks_sha256=sha(P / 'original-stream-transport-software-checks.json'),
        stream_entry_sha256=sha(entry), registered_metadata_current_before_stream=True,
        remote_root=ROOT, long_source_read_started=False, numeric_started=False)
    contract_raw = json.dumps(source_contract, indent=2) + '\n'
    files = {
        entry.name: entry.read_text(),
        'rank4-original-member-inventory.json': inventory_path.read_text(),
        'source-stream-execution-contract.json': contract_raw}
    claim = P / 'rank4-sequence0077-source-stream-local-once.json'
    safe = {'at':datetime.datetime.now().astimezone().isoformat(),
            'remote_root':ROOT,'source_task':task.id,'artifact':'replay-rank4',
            'registered_bytes':artifact.size,'registered_sha256':artifact.hash,
            'files':{n:{'bytes':len(text.encode()),'sha256':hashlib.sha256(text.encode()).hexdigest()} for n,text in files.items()},
            'credential_values_persisted':False,'numeric_execution':False,'automatic_retry':False}
    with claim.open('x') as f:
        json.dump(safe, f, indent=2)
        f.write('\n')
    payload = {'root':ROOT,'url':url,'headers_in_memory':headers,
               'registered_bytes':artifact.size,'registered_sha256':artifact.hash,
               'files':{n:{'text':text,'sha256':hashlib.sha256(text.encode()).hexdigest()} for n,text in files.items()}}
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                             'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
                            input=json.dumps(payload),capture_output=True,text=True)
    receipt = {'at':datetime.datetime.now().astimezone().isoformat(),
               'SSH_observed_exit_code':result.returncode,
               'stdout':result.stdout,'stderr':result.stderr,
               'credential_values_persisted':False,'numeric_execution':False,
               'automatic_retry':False}
    (P / 'rank4-sequence0077-source-stream-launch-observed.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
