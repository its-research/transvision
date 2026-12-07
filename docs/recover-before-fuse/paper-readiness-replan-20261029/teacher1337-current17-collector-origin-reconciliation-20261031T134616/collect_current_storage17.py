"""Join original storage collectors using actual source directories and current bytes.
Default inspection never scans large data. --collect-current-bytes requires all17
original terminal collectors, and never launches conversion or numerical work.
"""
from pathlib import Path
import argparse,ast,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
ROOT=P.parent
OLD=ROOT/'teacher1337-remaining17-local-storage-preparation-20261030T075419'
NEW=ROOT/'teacher1337-local0005-interruption-storage-retry-preparation-20261031'
ORIGINAL_SHA='ae8c81deac1cc867ab056281352b918fb4d60a1b476dfd20d6e00bbefa2c072b'
CURRENT_SHA='dfffcd653a10fbccb9988b4926c9555946742dcfb37190d2d82d5fac0a209939'
HELPER_SHA='83834b09a31c4354c36e5711d65793b51112d96a448fed78e5528f39d557883c'
ORIGINAL_COLLECTOR_SHA='66f986c3276b2bf8ac039fe2ef77f3405cc0bc8f9b8ecdf5bc8dc086575eb58d'
RETRY_COLLECTOR_SHA='777ff9287a4f161f6edee4b468c99f9ae7a4d5da94f7b75b30ffc4fdc47e809e'
BASE=ROOT/'teacher1337-sequence0055-storage-preparation-20261030'

def identity(path):
 s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def regular(path):
 path=Path(path);assert path.is_file() and not any(q.is_symlink() for q in (path,*path.parents));return path

def sha(path):
 with regular(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def ref(path):
 path=regular(path);return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))

def read_ref(pin):
 assert ref(pin['path'])=={k:pin[k] for k in ('path','bytes','sha256')}
 return json.loads(Path(pin['path']).read_bytes())

def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def contract():
 old_path=OLD/'remaining17-source-bound-storage-preparation.json';cur_path=NEW/'current-storage-series-source-aware-manifest.json'
 assert sha(old_path)==ORIGINAL_SHA and sha(cur_path)==CURRENT_SHA
 old=json.loads(old_path.read_bytes());cur=json.loads(cur_path.read_bytes())
 a={r['sequence']:r for r in old['entries']};b={r['sequence']:r for r in cur['entries']}
 assert len(a)==len(b)==17 and a.keys()==b.keys()
 assert cur['execution_order_by_source_bytes_only_not_runtime_prediction']==old['execution_order_by_source_bytes_only_not_runtime_prediction']
 assert cur['baseline0055_live_entry']==old['baseline0055_live_entry'] and cur['baseline0055_preparation']==old['baseline0055_preparation']
 for sid in a:
  if sid!='0005':assert a[sid]==b[sid]
  else:
   assert a[sid]['database']==b[sid]['database'] and a[sid]['source_receipt']==b[sid]['source_receipt']
   assert Path(b[sid]['entry']['path']).parent==NEW and a[sid]['entry']['sha256']==b[sid]['entry']['sha256']
 auth=NEW/'direct-human-retry-once-approval.json'
 assert sha(auth)=='5427545505f94ec7cbaba1b1ca582e555f1b66193055165c8ab0515a5a1cee83'
 authority=json.loads(auth.read_bytes())
 assert authority['approved'] and authority['direct_human_reply_received'] and authority['execution_count']==1
 assert authority['manifest_SHA']==CURRENT_SHA and authority['preparation_SHA']==b['0005']['preparation']['sha256'] and authority['source_entry_SHA']==b['0005']['entry']['sha256']
 assert authority['preserve_original7_and_interrupted_database_and_journal'] and not authority['automatic_retry']
 assert sha(NEW/'advance_source_aware_storage.py')==HELPER_SHA
 assert sha(OLD/'collect_local_storage_once.py')==ORIGINAL_COLLECTOR_SHA
 assert sha(NEW/'collect_local_storage_once.py')==RETRY_COLLECTOR_SHA
 def collector_functions(path):
  return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
 assert collector_functions(OLD/'collect_local_storage_once.py')==collector_functions(NEW/'collect_local_storage_once.py')
 assert set(collector_functions(OLD/'collect_local_storage_once.py'))=={'sha','ref','identity','collect'}

 def function_ast(path,name):
  return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
 assert sha(OLD/'advance_one_local_storage_once.py')=='9caec4ce3c4f791c8081a59a82853fe1e38ee0cc865776b138d54b53e78d7e76'
 assert function_ast(OLD/'advance_one_local_storage_once.py','completed_storage')==function_ast(NEW/'advance_source_aware_storage.py','completed_storage')
 helper=module(NEW/'advance_source_aware_storage.py','actual_storage_state_only')
 return cur,helper

def inspect():
 manifest,helper=contract();rows=[]
 base_prep=read_ref(manifest['baseline0055_preparation'])
 assert sha(manifest['baseline0055_live_entry']['path'])==base_prep['entry_sha256']==manifest['baseline0055_live_entry']['sha256']
 for row in [dict(sequence='0055',preparation=manifest['baseline0055_preparation'],entry=manifest['baseline0055_live_entry'])]+manifest['entries']:
  prep=read_ref(row['preparation']);assert prep['sequence']==row['sequence'] and prep['seed']==1337
  assert sha(row['entry']['path'])==row['entry']['sha256']==prep['entry_sha256']
  folder=Path(row['entry']['path']).parent;state=helper.completed_storage(folder,prep)
  collection=folder/'complete-storage-qualified-followup.json'
  rows.append(dict(sequence=row['sequence'],folder=str(folder),preparation=row['preparation'],entry=row['entry'],state=state['state'],final_collector_exists=collection.exists()))
 ready=all(r['state']=='complete_storage_only' and r['final_collector_exists'] for r in rows)
 return dict(at=datetime.datetime.now().astimezone().isoformat(),kind='current_source_17_storage_predecessor_inspection_v1',all17_plus_baseline_terminal_and_final_collectors=ready,held=None if ready else 'original_terminal_and_final_SHA_collectors_missing',rows=rows,large_file_hashes_executed=0,new_conversion_or_numeric_or_transfer_execution=False),helper

def validate_final_record(r,prep,baseline):
 assert r['sequence']==prep['sequence'] and r['seed']==1337 and r['source_task']==prep['source_task']
 assert r['source_preparation']['sha256']==sha(Path(r['source_preparation']['path']))
 assert r['original_source_bytes']==prep['database']['bytes'] and r['original_source_SHA']==prep['database']['sha256']
 assert r['all_schema_witness_key_order_and_original_witness_bytes_verified'] is True
 assert r['storage_fidelity_only'] is True and r['new_numerical_acceptance'] is False and r['full_teacher_or_A_K_complete'] is False
 assert r['all_original_and_intermediate_files_preserved'] is True
 if baseline:
  assert r['kind']=='teacher1337_0055_complete_local_lossless_storage_qualified_readback_v1'
  assert r['stored_gzip_full_SHA_recomputed_in_followup'] and r['large_original_and_decoded_SHA_reused_from_completed_flow_with_stat_identity_unchanged']
  assert r['cross_host_transfer'] is False
 else:
  assert r['kind']=='completed_local_storage_source_bound_final_readback_v1'
  assert r['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and r['original7_SHA_reused_from_completed_flow_with_all_stat_identities_unchanged']
  assert r['source_transfer'] is False

def validate_current_file(pin,old_identity):
 path=regular(pin['path']);before=identity(path);assert before[2]==pin['bytes']
 reused=old_identity is not None and before==old_identity
 if not reused:assert sha(path)==pin['sha256'],'changed identity requires full expected byte SHA'
 assert identity(path)==before,'file changed during byte validation'
 return dict(file=pin,current_identity=before,prior_identity=old_identity,complete_byte_SHA_recomputed=not reused,unchanged_original_final_SHA_proof_reused=reused)

def collect_one(row):
 prep=read_ref(row['preparation']);folder=Path(row['folder']);attempt=folder/'attempt-once';sid=row['sequence'];baseline=sid=='0055'
 rpath=folder/'complete-storage-qualified-followup.json';r=json.loads(rpath.read_bytes());validate_final_record(r,prep,baseline)
 assert r['source_preparation']==row['preparation']
 if not baseline:
  expected=NEW/'collect_local_storage_once.py' if sid in ('0005','0004') else OLD/'collect_local_storage_once.py'
  assert r['collector']==ref(expected)
  assert r['collector']['sha256']==(RETRY_COLLECTOR_SHA if sid in ('0005','0004') else ORIGINAL_COLLECTOR_SHA)
 ck='original_complete_storage_receipt' if baseline else 'original_complete_receipt'
 sk='sealer_full_decoded_and_stored_SHA_receipt' if baseline else 'sealed_readback'
 complete=read_ref(r[ck]);independent=read_ref(r['independent_byte_and_typed_table_receipt']);sealed=read_ref(r[sk]);end=read_ref(r['actual_exit']);assert end['exit_code']==0
 assert complete['original_database']==prep['database'] and complete['sealed']==sealed
 assert complete['independent_storage_receipt_sha256']==r['independent_byte_and_typed_table_receipt']['sha256']
 assert independent['all_original_witness_bytes_independently_equal'] and independent['all_original_nonwitness_typed_tables_independently_equal'] and independent['schema_and_witness_key_order_preserved']
 storage_path=attempt/('sequence'+sid+'.compact.sqlite.storage.json');storage_pin=ref(storage_path);assert storage_pin['sha256']==independent['storage_receipt_sha256'];storage=json.loads(storage_path.read_bytes())
 assert independent['source_sha256']==storage['source_sha256']==prep['database']['sha256']
 assert independent['compact_sha256']==storage['output_sha256']==complete['compact_sha256']==sealed['decoded_sha256']==r['compact_SHA']
 assert independent['tables']==storage['tables'] and independent['witnesses']==storage['witnesses']==r['witnesses']
 assert r['compact_bytes']==complete['compact_bytes']==sealed['decoded_bytes'] and r['stored_bytes']==sealed['stored_bytes'] and r['stored_SHA']==sealed['stored_sha256']
 original=read_ref(dict(path=str(attempt/'original7-source-full-SHA-readback.json'),bytes=(attempt/'original7-source-full-SHA-readback.json').stat().st_size,sha256=sha(attempt/'original7-source-full-SHA-readback.json')))
 assert original['all7_SHA_equal'] and original['files']==prep['original_files'] and len(original['files'])==7
 pins=[{k:v[k] for k in ('path','bytes','sha256')} for v in prep['original_files']]
 pins+=[dict(path=str(attempt/('sequence'+sid+'.compact.sqlite')),bytes=r['compact_bytes'],sha256=r['compact_SHA']),dict(path=str(attempt/('sequence'+sid+'.compact.sqlite.gz')),bytes=r['stored_bytes'],sha256=r['stored_SHA']),r[ck],r['independent_byte_and_typed_table_receipt'],storage_pin,r[sk]]
 old=r.get('qualified_file_stat_identities',{})
 if not baseline:assert set(old)=={v['path'] for v in pins}
 files=[validate_current_file(v,old.get(v['path'])) for v in pins]
 for v in files:assert identity(v['file']['path'])==v['current_identity']
 return dict(sequence=sid,original_final_collection=ref(rpath),source_preparation=row['preparation'],actual_entry=row['entry'],files=files,storage_only=True,numerical_qualification=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--collect-current-bytes',action='store_true');args=ap.parse_args();observed,helper=inspect()
 if not args.collect_current_bytes or not observed['all17_plus_baseline_terminal_and_final_collectors']:
  print(json.dumps(observed,ensure_ascii=False));return
 out=P/'current17-plus0055-byte-qualified-index.json';assert not out.exists(),'existing complete index preserved; never replace it'
 rows=[collect_one(row) for row in observed['rows']]
 for row in rows:
  for v in row['files']:assert identity(v['file']['path'])==v['current_identity']
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='current_source17_plus_baseline_final_storage_byte_index_v1',entry=ref(Path(__file__)),original_manifest=ref(OLD/'remaining17-source-bound-storage-preparation.json'),current_manifest=ref(NEW/'current-storage-series-source-aware-manifest.json'),actual0005_specific_once_authority=ref(NEW/'direct-human-retry-once-approval.json'),original_17_sequences=17,baseline_sequences=1,rows=rows,new0005_directory_only_and_other16_rows_unchanged=True,all_original_terminal_and_final_collector_conditions_required=True,changed_stat_identity_requires_complete_expected_SHA=True,old_receipts_and_failed_directories_preserved=True,new_conversion_or_numeric_or_transfer_execution=False,full_teacher_or_A_K_complete=False)
 with out.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(path=str(out),sequences=len(rows),storage_only=True)))
if __name__=='__main__':main()
