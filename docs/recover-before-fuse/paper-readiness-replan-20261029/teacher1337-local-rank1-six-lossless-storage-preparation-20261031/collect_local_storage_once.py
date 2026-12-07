"""Source-bound final readback of a completed local storage attempt; never rerun it."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json
HERE=Path(__file__).resolve().parent
MANIFEST=HERE/'six-source-bound-storage-preparation.json'
MANIFEST_SHA='51c8228e99405b9d08ce776f0efe61e3ba32a970f0c4d1ee54753f71f50fcc81'
ADVANCER=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-remaining17-local-storage-preparation-20261030T075419/advance_one_local_storage_once.py')
ADVANCER_SHA='9caec4ce3c4f791c8081a59a82853fe1e38ee0cc865776b138d54b53e78d7e76'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for b in iter(lambda:stream.read(4194304),b''):h.update(b)
 return h.hexdigest()

def ref(p):
 p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))

def identity(p):
 s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def collect(sequence):
 assert sha(MANIFEST)==MANIFEST_SHA and sha(ADVANCER)==ADVANCER_SHA
 manifest=json.loads(MANIFEST.read_bytes());row=next(r for r in manifest['entries'] if r['sequence']==sequence)
 spec=importlib.util.spec_from_file_location('source_bound_storage_readback',ADVANCER)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 prep=module.read_ref(row['preparation']);folder=Path(row['entry']['path']).parent;attempt=folder/'attempt-once'
 assert sha(row['entry']['path'])==row['entry']['sha256']==prep['entry_sha256']
 state=module.completed_storage(folder,prep)
 if state['state']!='complete_storage_only':return dict(sequence=sequence,state=state['state'],no_attempt_started_or_retried=True)
 output=folder/'complete-storage-qualified-followup.json'
 if output.exists():
  previous=json.loads(output.read_bytes());assert previous['sequence']==sequence
  for path,value in previous['qualified_file_stat_identities'].items():assert identity(path)==value
  return dict(sequence=sequence,state='already_collected_unchanged_identity',existing_receipt=ref(output))
 # Full stored and decoded SHA are checked once on terminal collection, never on routine polling.
 checked=module.completed_storage(folder,prep,full_compressed_SHA=True)
 complete_path=attempt/'source-bound-lossless-storage-complete.json';complete=json.loads(complete_path.read_bytes())
 independent_path=attempt/'independent-storage-readback.json';independent=json.loads(independent_path.read_bytes())
 storage_path=attempt/('sequence'+sequence+'.compact.sqlite.storage.json');storage=json.loads(storage_path.read_bytes())
 sealed_path=attempt/'sealed-compact-full-byte-readback.json';sealed=json.loads(sealed_path.read_bytes())
 assert independent['schema_and_witness_key_order_preserved'] is True
 assert independent['storage_receipt_sha256']==sha(storage_path)
 assert independent['tables']==storage['tables'] and independent['witnesses']==storage['witnesses']
 assert independent['source_sha256']==storage['source_sha256']==prep['database']['sha256']
 compact=attempt/('sequence'+sequence+'.compact.sqlite');gzip=attempt/('sequence'+sequence+'.compact.sqlite.gz')
 assert compact.stat().st_size==complete['compact_bytes']==sealed['decoded_bytes']
 assert sha(compact)==complete['compact_sha256']==sealed['decoded_sha256']==independent['compact_sha256']==storage['output_sha256']
 begin=json.loads((attempt/'actual-start.json').read_bytes());end=json.loads((attempt/'actual-exit.json').read_bytes());assert end['exit_code']==0
 original=json.loads((attempt/'original7-source-full-SHA-readback.json').read_bytes());assert original['all7_SHA_equal'] is True and original['files']==prep['original_files']
 identities={}
 for pin in prep['original_files']:
  path=Path(pin['path']);assert not any(x.is_symlink() for x in (path,*path.parents))
  current=identity(path);assert current==begin['source_original_stat_identities'][str(path)];identities[str(path)]=current
 for path in [compact,gzip,complete_path,independent_path,storage_path,sealed_path]:identities[str(path)]=identity(path)
 wall=(datetime.datetime.fromisoformat(end['at'])-datetime.datetime.fromisoformat(begin['at'])).total_seconds()
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='completed_local_storage_source_bound_final_readback_v1',sequence=sequence,seed=1337,source_task=prep['source_task'],source_preparation=row['preparation'],original_complete_receipt=ref(complete_path),independent_byte_and_typed_table_receipt=ref(independent_path),sealed_readback=ref(sealed_path),actual_exit=ref(attempt/'actual-exit.json'),original_source_bytes=prep['database']['bytes'],original_source_SHA=prep['database']['sha256'],compact_bytes=compact.stat().st_size,compact_SHA=sealed['decoded_sha256'],stored_bytes=gzip.stat().st_size,stored_SHA=sealed['stored_sha256'],full_stored_and_decoded_SHA_reread_on_terminal_collection=True,original7_SHA_reused_from_completed_flow_with_all_stat_identities_unchanged=True,qualified_file_stat_identities=identities,witnesses=independent['witnesses'],nonwitness_typed_tables=len(independent['tables']),all_schema_witness_key_order_and_original_witness_bytes_verified=True,stored_reduction_fraction=1-gzip.stat().st_size/prep['database']['bytes'],actual_started=begin['at'],actual_exit_at=end['at'],actual_wall_seconds=wall,CPU_total_not_recorded=True,storage_fidelity_only=True,new_numerical_acceptance=False,source_transfer=False,all_original_and_intermediate_files_preserved=True,full_teacher_or_A_K_complete=False,collector=ref(Path(__file__)))
 with output.open('x') as stream:json.dump(record,stream,ensure_ascii=False,indent=2);stream.write('\n')
 return dict(sequence=sequence,state='complete_storage_only',receipt=ref(output),witnesses=record['witnesses'],stored_bytes=record['stored_bytes'],actual_wall_seconds=wall,numerical_qualification=False)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--sequence',required=True);args=parser.parse_args();print(json.dumps(collect(args.sequence),ensure_ascii=False))
