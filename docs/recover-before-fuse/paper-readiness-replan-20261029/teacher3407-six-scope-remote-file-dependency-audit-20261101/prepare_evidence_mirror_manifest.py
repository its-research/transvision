"""Prepare bounded metadata-only mirror plan, digest on112; never stage payloads."""
from pathlib import Path
import json,subprocess,shlex
HERE=Path(__file__).absolute().parent
first=json.loads((HERE/'explicit-dependency-resolution-v2-on112.json').read_text())
extra=json.loads((HERE/'existing112-additional-source-resolution.json').read_text())
plan=dict(kind='teacher3407_original_five_scope_evidence_mirror_candidate_v1',existing112=first['resolved_existing112']+extra['newly_resolved'],Mac_to112=extra['remaining'],remote_owned_root='/home/lbin/rbf-teacher3407-five-scope-evidence-mirror-20261101',original_virtual_base='/Volumes/Data/test/recover-before-fuse',database_payload_transfer=False,original_reader_execution=False,automatic_retry=False,authorization_required_for_new_payload_transfer=True,authorization_record=None,complete_dependency_closure_not_yet_proved=True)
f=HERE/'small-evidence-mirror-manifest.json';f.write_text(json.dumps(plan,indent=2)+'\n')
remote=r'''
import json,sys,hashlib,datetime
raw=sys.stdin.buffer.read();p=json.loads(raw);seen={}
for row in p['existing112']+p['Mac_to112']:
 r=row['reference'];assert set(r)=={'path','bytes','sha256'};assert r['path'].startswith(p['original_virtual_base']+'/');assert '..' not in r['path'].split('/');assert r['bytes']>=0 and len(r['sha256'])==64
 assert r['path'] not in seen;seen[r['path']]=r
assert len(seen)==694 and p['database_payload_transfer'] is False
assert all(not r['path'].endswith(('.sqlite','.sqlite.gz','.sqlite.xz')) for r in seen.values())
print(json.dumps(dict(kind='original_small_evidence_mirror_manifest_SHA_and_scope_on112',at=datetime.datetime.now().astimezone().isoformat(),manifest_bytes=len(raw),manifest_sha256=hashlib.sha256(raw).hexdigest(),total_files=len(seen),total_bytes=sum(r['bytes'] for r in seen.values()),new_cross_host_files=len(p['Mac_to112']),new_cross_host_bytes=sum(v['reference']['bytes'] for v in p['Mac_to112']),existing112_files=len(p['existing112']),existing112_bytes=sum(v['reference']['bytes'] for v in p['existing112']),actual_payload_transfer_executed=False,original_database_payloads_in_manifest=False,original_reader_execution=False,full_teacher_accepted=False)))
'''
with f.open('rb') as source:r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],stdin=source,capture_output=True,text=True,timeout=30)
assert r.returncode==0,r.stderr
with (HERE/'small-evidence-mirror-manifest-SHA-on112.json').open('x') as out:out.write(r.stdout+'\n')
print(r.stdout)
