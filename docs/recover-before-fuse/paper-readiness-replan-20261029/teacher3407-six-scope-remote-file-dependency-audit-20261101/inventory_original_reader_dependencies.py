"""Bookkeep explicit file references only; all digest/size aggregation on112.
No payload transfer, original reader execution, or scientific acceptance.
"""
from pathlib import Path
import json, shlex, subprocess
HERE=Path(__file__).absolute().parent
P=HERE.parent
F=P/'priority-source-aware-transition'
def read(p): return json.loads(Path(p).read_text())
refs=[];metadata=[]
def add(r,role):
    assert isinstance(r,dict) and {'path','bytes','sha256'}<=set(r)
    refs.append(dict(reference={k:r[k] for k in ('path','bytes','sha256')},role=role))
def many(values,role):
    for r in values:add(r,role)
index=read(P/'full46-source-aware-five-scope-completion-20261030/summary-schema-v2/full46-source-aware-five-scope-report-index.json')
pins=read(F/'source-pins.json')
scope=read(F/'remaining-original-teacher-scopes-20261029.json')
schema=read(F/'five-scope-compatibility-preparation-20261029/compatibility-report.json')
cache=read(F/'seed3407-original-cache-context-preparation-20261029/constructor-only-binding.json')
add(scope['input_manifest'],'original_manifest');add(pins['inputs']['joiner'],'import_only_target_joiner')
many(scope['complete_supplement_request']['oracles'].values(),'frozen_oracle_source')
add(schema['versioned_structure'],'versioned_structure_source')
many(cache['sources'].values(),'cache_source');many(cache['constructor_read_files'],'cache_constructor_read_file')
add(cache['checkpoint'],'checkpoint');add(cache['cache_member_inventory'],'cache_member_inventory')
for row in index['reports']:
    sid=row['sequence_id'];r=read(row['receipt']['path']);add(row['receipt'],'receipt/'+sid)
    c=read(r['completion']['path']);add(r['completion'],'completion/'+sid);add(r['process_exit'],'terminal/'+sid)
    if sid=='0056':
        add(r['collector'],'cross_attempt_collector');add(c['release'],'cross_attempt_release')
        many(c['sources'].values(),'cross_attempt_sources')
        many(r['complete_attempt_files'],'cross_attempt_complete_files')
        many(r['reused_original_reports'].values(),'cross_attempt_reused_reports')
        many(r['new_scope_reports'].values(),'cross_attempt_new_reports')
    else:
        t=read(r['process_exit']['path']);add(t['stdout'],'terminal_stdout/'+sid)
        for k in ('attempt_start','source_readback','cache_readback'):
            add(c[k],k+'/'+sid)
        many([s['report'] for s in c['stages'].values()],'five_report/'+sid)
        for f in r['complete_attempt_files']:
            if f==c['database']:metadata.append(dict(sequence=sid,reference=f,requirement='original_current_file_exists_regular_and_exact_size'))
            else:add(f,'complete_attempt_file/'+sid)
fixed={
 F/'run_original_five_scopes_once.py':'26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377',
 F/'run_remaining_five_scope_sequence_once.py':'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26',
 F/'collect_original_five_scopes_once.py':'56b920b167c072ece2f76a56fdef88c560cf3792b5e1eb532a8721bb66af56ad',
 F/'collect_remaining_five_scope_sequence.py':'9881811dad18c5d2b005702a32fe5ff59eea1977fe41bea1bdc7cedc6576c329',
 F/'join_original_six_scope_reports.py':'7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75',
 F/'source-pins.json':'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa',
 F/'remaining-original-teacher-scopes-20261029.json':'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7',
 F/'five-scope-compatibility-preparation-20261029/compatibility-report.json':'f7d9834d8011feedb1bd5989f095412b24d1fd41587e7a7278243d9f2ca06069',
 F/'seed3407-original-cache-context-preparation-20261029/constructor-only-binding.json':'0b67b70a7704324435aa8aa525a1cae6537c060cc3ed05082ca9d4865eee652b',
 F/'cross-attempt0056-reader/read_collected0056.py':'e04e91adefc076f1f82fdea10d4e2f277079ea523ec7cd691cbc6f437e3b374f',
 P/'full46-source-aware-five-scope-completion-20261030/source_aware_five_reports.py':'61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871',
 P/'full46-source-aware-five-scope-completion-20261030/summary-schema-v2/full46-source-aware-five-scope-report-index.json':'eb255089f06c0ca752b37ed20eb3f6f888b9ec8dab43a102e2915d4ef2f0612b',
 Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'):'24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8',
 Path('/Volumes/Data/test/recover-before-fuse/teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'):'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3',
}
for path,sha in fixed.items():
    add(dict(path=str(path),bytes=path.stat().st_size,sha256=sha),'fixed_original_contract_import_or_index')
manifest=read(scope['input_manifest']['path'])
pilot=next(row for row in manifest['rows'] if row['sequence_id']=='0087')
add(dict(path=pilot['archive_path'],bytes=pilot['archive_bytes'],sha256=pilot['archive_sha256']),'existing_original0087_archive')
payload=dict(kind='explicit_original_reader_reference_inventory_not_transport_authorization',references=refs,database_metadata_only=metadata)
(HERE/'explicit-reader-reference-input-v2.json').write_text(json.dumps(payload,indent=2)+'\n')
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,datetime
p=json.load(sys.stdin);by={}
for row in p['references']:
 r=row['reference'];path=r['path'];assert path.startswith('/Volumes/Data/test/recover-before-fuse/');assert isinstance(r['bytes'],int) and r['bytes']>=0 and len(r['sha256'])==64
 if path in by:assert by[path]['reference']==r
 else:by[path]=dict(reference=r,roles=[])
 by[path]['roles'].append(row['role'])
roots=[Path('/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028'),Path('/home/lbin/rbf-teacher-runtime-references-20261022')]
candidates={}
archive='/Volumes/Data/test/recover-before-fuse/teacher3407-full0087-reference-complete-observation-20261028T0935/archives/832a23d19dec4ddab3aa07963e5f6b27/replay-rank3-sequence0087.tar.gz'
# The exact original archive path is taken from the pinned input manifest below;
# an existing112 candidate is offered only for an exact SHA-bound archive ref.
for row in p['references']:
 if row['role']=='existing_original0087_archive':
  candidates[row['reference']['path']]=[roots[0]/'archives/832a23d19dec4ddab3aa07963e5f6b27/replay-rank3-sequence0087.tar.gz']
for root in roots:
 m=root/'references/manifest.json'
 if not m.is_file():continue
 manifest=json.loads(m.read_bytes())
 for item in manifest['files']:
  path=item.get('original_path');candidate=m.parent/item['member']
  candidates.setdefault(path,[]).append(candidate)
base=Path('/Volumes/Data/test/recover-before-fuse');mirror=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl')
resolved=[];missing=[];bad=[]
for path,row in sorted(by.items()):
 r=row['reference'];options=[Path(path),mirror/Path(path).relative_to(base)]+candidates.get(path,[])
 found=None
 for q in options:
  if not q.is_file() or q.is_symlink() or q.stat().st_size!=r['bytes']:continue
  h=hashlib.sha256()
  with q.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  if h.hexdigest()==r['sha256']:found=str(q);break
  bad.append(dict(expected=r,candidate=str(q),issue='SHA_mismatch'))
 if found:resolved.append(dict(reference=r,existing112_path=found,complete_SHA_verified_on112=True))
 else:missing.append(row)
result=dict(kind='original_five_scope_dependency_reference_inventory_and_existing112_resolution',at=datetime.datetime.now().astimezone().isoformat(),explicit_unique_file_count=len(by),explicit_unique_file_bytes=sum(v['reference']['bytes'] for v in by.values()),resolved_existing112_count=len(resolved),resolved_existing112_bytes=sum(v['reference']['bytes'] for v in resolved),missing_count=len(missing),missing_bytes=sum(v['reference']['bytes'] for v in missing),resolved_existing112=resolved,not_resolved=missing,wrong_existing_copies=bad,original_database_metadata_only=p['database_metadata_only'],original_database_bodies_read=False,new_source_or_report_payloads_transferred=False,original_reader_functions_executed=False,dependency_closure_complete=False,additional_fixed_import_contract_index_and_pilot_dependencies_required=True,full_teacher_qualified=False)
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=90)
with (HERE/'explicit-dependency-resolution-v2-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
with (HERE/'explicit-dependency-resolution-v2-on112.json').open('x') as f:f.write(r.stdout+'\n')
report=json.loads(r.stdout)
print(json.dumps({k:v for k,v in report.items() if k not in ('resolved_existing112','not_resolved','original_database_metadata_only','wrong_existing_copies')}))
