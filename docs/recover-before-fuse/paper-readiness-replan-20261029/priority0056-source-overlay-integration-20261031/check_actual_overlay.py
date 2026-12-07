"""Local metadata assembly controls; no oracle, training, remote or task calls."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json,sys
from unittest.mock import patch
from merge_preserved_catalog import merge_catalog
HERE=Path(__file__).resolve().parent;PLAN=HERE.parent;OLD=PLAN/'priority-source-aware-transition'
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(p):p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=sha(b))
def checked(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def module(p,n):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(p,v):
 with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def reject(fn,label):
 try:fn()
 except (ValueError,AssertionError,KeyError,FileNotFoundError):return label
 raise AssertionError('did not reject '+label)
prep=json.loads((OLD/'actual-consumer-cross0056-gpu-visible-20261030/candidate-preparation.json').read_bytes())
assert ref(OLD/'actual-consumer-cross0056-gpu-visible-20261030/candidate-preparation.json')['sha256']=='e0e9b592160febeb6c224773db5c83293325b3faad8231be18049ef89cc238b1'
assert ref(prep['reader']['path'])==prep['reader'];reader=module(prep['reader']['path'],'original_cross0056_reader')
overlay=checked(prep['relocated_catalog']);overlay_root=Path(prep['relocated_catalog']['path']).parent;assert len(overlay['files'])==31
base_prep=json.loads((OLD/'portable-evidence-reader-readiness-20261029.json').read_bytes());base=checked(base_prep['catalog']);base_root=Path(base_prep['catalog']['path']).parent
assert len(base['files'])==327
source_readbacks=[]
for label,root,catalog in [('existing0087',base_root,base),('actual0056',overlay_root,overlay)]:
 for row in catalog['files']:
  f=root/row['relative_path'];actual=ref(f);assert (actual['bytes'],actual['sha256'])==(row['bytes'],row['sha256'])
  if label=='actual0056':
   origin=ref(Path(row['source_path']));assert (origin['bytes'],origin['sha256'])==(row['bytes'],row['sha256'])
  source_readbacks.append(dict(scope=label,source_identity=row['source_path'],mapped=actual))
merged,copies,reused=merge_catalog(base,overlay)
assert len(copies)+len(reused)==31 and len(merged['files'])==327+len(copies)
out=HERE/'actual0087-plus0056-source-only';assert not out.exists();out.mkdir()
for row in base['files']:
 dest=out/row['relative_path'];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((base_root/row['relative_path']).read_bytes())
for item in copies:
 dest=out/item['destination_relative_path'];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((overlay_root/item['source_relative_path']).read_bytes())
save(out/'catalog.json',merged);e=reader.Evidence(out,ref(out/'catalog.json')['sha256'])
for row in merged['files']:e.raw(e.ref(row['source_path']))
# Use the real frozen source/context construction, not synthetic0056 fields.
sys.path.insert(0,str(OLD));import join_original_six_scope_reports as original
assert ref(OLD/'join_original_six_scope_reports.py')['sha256']=='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
base_context,data,pins,reference,_=original.load_contract();context=original.sequence_context(base_context,data,reference,'0056')
receipt=prep['actual0056_receipt'];old_result=json.loads((OLD/'cross-attempt0056-reader/actual0056-readback-controls.json').read_bytes())
opened=[];native_open=Path.open
# The consumption phase can access only the new merged bundle.
def guarded(path,*args,**kwargs):
 assert path.is_relative_to(out),'original absolute path accessed during relocated consumption: '+str(path)
 opened.append(str(path));return native_open(path,*args,**kwargs)
with patch.object(Path,'open',guarded):
 values,reports=reader.read0056(receipt,context,e.json,e.raw)
 e.recheck()
assert reports==old_result['report_refs'] and set(values)==set(old_result['report_refs'])
for name,pin in reports.items():assert values[name]==checked(pin)
original.remaining.validate(values,context)
checks=['actual327base and31overlay mapped bytes match pinned catalogs','all31original0056 source bytes equal relocated bytes','all0056 report values match previously qualified reports','frozen original five-report validator accepts unchanged values','all consumption opens below merged bundle','non-file roots and original0087 scope unchanged']
# Catalog conflicts and path traversal must fail before staging.
for name,mutate in [
 ('wrong0056count',lambda b,o:o['files'].pop()),
 ('duplicate0056source',lambda b,o:o['files'].__setitem__(1,copy.deepcopy(o['files'][0]))),
 ('unsafe0056destination',lambda b,o:o['files'][0].update(relative_path='../escape')),
 ('absolute0056destination',lambda b,o:o['files'][0].update(relative_path='/escape')),
 ('bad0056SHA',lambda b,o:o['files'][0].update(sha256='x'*64)),
 ('negative0056size',lambda b,o:o['files'][0].update(bytes=-1))]:
 b,o=copy.deepcopy((base,overlay));mutate(b,o);checks.append(reject(lambda:merge_catalog(b,o),name))
assert reused
b,o=copy.deepcopy((base,overlay));next(r for r in o['files'] if r['source_path']==reused[0])['sha256']='0'*64
checks.append(reject(lambda:merge_catalog(b,o),'existing_source_SHA_conflict'))
b,o=copy.deepcopy((base,overlay));first=copies[0];b['files'].append(dict(source_path='/distinct/source',relative_path=first['destination_relative_path'],bytes=0,sha256=sha(b'')))
checks.append(reject(lambda:merge_catalog(b,o),'destination_collision'))
first=copies[0];target=out/first['destination_relative_path'];raw=target.read_bytes();target.write_bytes(raw+b' ')
checks.append(reject(lambda:e.raw(e.ref(first['source_path'])),'tampered_staged_bytes'))
target.write_bytes(raw);assert sha(target.read_bytes())==first['sha256']
checks.append(reject(lambda:reader.verify(out,e.catalog_sha,complete=True),'pilot_and0056_metadata_cannot_admit_full46'))
e.recheck()
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='actual0056_preserved_source_overlay_local_integration_v1',source_consumer_preparation=ref(OLD/'actual-consumer-cross0056-gpu-visible-20261030/candidate-preparation.json'),frozen_reader=prep['reader'],base_catalog=base_prep['catalog'],overlay_catalog=prep['relocated_catalog'],merged_catalog=ref(out/'catalog.json'),merge_entry=ref(HERE/'merge_preserved_catalog.py'),check_entry=ref(Path(__file__)),original0056_source_files=31,original0056_source_bytes=sum(x['bytes'] for x in overlay['files']),base_files=327,newly_copied_files=len(copies),reused_existing_exact_source_files=len(reused),merged_files=len(merged['files']),merged_file_bytes=sum(x['bytes'] for x in merged['files']),checks=checks,checks_passed=len(checks),copy_plan=copies,reused_source_identities=reused,consumption_open_count=len(opened),all_reads_below_bundle=True,original_JSON_bytes_rewritten=False,large_database_or_cache_copied=False,numerical_oracle_or_model_executed=False,full46_real_evidence_available=False,priority_training_admitted=False,Linux_runtime_qualified=False,publication_or_remote_calls=0,new_numeric_acceptance=False,goal_complete=False,remaining=['Original full45 target terminal/readback and complete46 source/model join','Complete46 request, merged catalog roots and original48 consumer gates','Explicit package/execution authority and real frozen Linux admission'])
save(HERE/'current-source-readbacks.json',source_readbacks);proof['full_current_byte_readbacks']=ref(HERE/'current-source-readbacks.json');save(HERE/'complete-local-overlay-preparation.json',proof)
print(json.dumps({k:proof[k] for k in ['original0056_source_files','original0056_source_bytes','newly_copied_files','reused_existing_exact_source_files','merged_files','checks_passed','priority_training_admitted']}))
