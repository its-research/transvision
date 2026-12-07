"""Admit only the actual current-source17 byte index and unchanged current files.
No large hashes, conversion, numerical work, transfer or task operations.
Changed current identity always holds; it is never interpreted as byte equality.
"""
from pathlib import Path
import hashlib,importlib.util,json
P=Path(__file__).resolve().parent
GATE=P.parent/'teacher1337-source-aware-storage17-handoff-20261031/collect_current_storage17.py'
GATE_SHA='5dbd9ca1a28239ee54925b655995b6dcacb37c960146e5aef858b2b4f4bd44cd'
INDEX=GATE.parent/'current17-plus0055-byte-qualified-index.json'
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_gate():
 assert sha(GATE)==GATE_SHA
 spec=importlib.util.spec_from_file_location('pinned_actual_source17_storage_index_gate',GATE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def validate_file_proof(record,pin,original_identity,gate):
 assert record['file']==pin
 assert gate.identity(gate.regular(pin['path']))==record['current_identity']
 assert record['current_identity'][2]==pin['bytes']
 assert record['prior_identity']==original_identity
 if record['complete_byte_SHA_recomputed'] is True:
  assert record['unchanged_original_final_SHA_proof_reused'] is False
 else:
  assert record['complete_byte_SHA_recomputed'] is False and record['unchanged_original_final_SHA_proof_reused'] is True
  assert original_identity is not None and original_identity==record['current_identity']
 return True

def validate_index(index,observed,gate):
 assert observed['all17_plus_baseline_terminal_and_final_collectors']
 assert index['kind']=='current_source17_plus_baseline_final_storage_byte_index_v1'
 assert index['entry']==gate.ref(GATE)
 assert index['original_17_sequences']==17 and index['baseline_sequences']==1
 for key in ('new0005_directory_only_and_other16_rows_unchanged','all_original_terminal_and_final_collector_conditions_required','changed_stat_identity_requires_complete_expected_SHA','old_receipts_and_failed_directories_preserved'):assert index[key] is True
 assert index['new_conversion_or_numeric_or_transfer_execution'] is False and index['full_teacher_or_A_K_complete'] is False
 assert index['original_manifest']==gate.ref(gate.OLD/'remaining17-source-bound-storage-preparation.json')
 assert index['current_manifest']==gate.ref(gate.NEW/'current-storage-series-source-aware-manifest.json')
 assert index['actual0005_specific_once_authority']==gate.ref(gate.NEW/'direct-human-retry-once-approval.json')
 expected={r['sequence']:r for r in observed['rows']};actual={r['sequence']:r for r in index['rows']}
 assert len(index['rows'])==len(actual)==len(expected)==18 and set(actual)==set(expected)
 for sid,row in expected.items():
  item=actual[sid];prep=gate.read_ref(row['preparation']);folder=Path(row['folder']);attempt=folder/'attempt-once';base=sid=='0055'
  assert item['source_preparation']==row['preparation'] and item['actual_entry']==row['entry']
  assert item['storage_only'] is True and item['numerical_qualification'] is False
  path=folder/'complete-storage-qualified-followup.json';assert item['original_final_collection']==gate.ref(path)
  receipt=json.loads(path.read_bytes());gate.validate_final_record(receipt,prep,base)
  ck='original_complete_storage_receipt' if base else 'original_complete_receipt';sk='sealer_full_decoded_and_stored_SHA_receipt' if base else 'sealed_readback'
  for key in (ck,sk,'independent_byte_and_typed_table_receipt','actual_exit'):gate.read_ref(receipt[key])
  pins=[{k:v[k] for k in ('path','bytes','sha256')} for v in prep['original_files']]
  pins+=[dict(path=str(attempt/('sequence'+sid+'.compact.sqlite')),bytes=receipt['compact_bytes'],sha256=receipt['compact_SHA']),dict(path=str(attempt/('sequence'+sid+'.compact.sqlite.gz')),bytes=receipt['stored_bytes'],sha256=receipt['stored_SHA']),receipt[ck],receipt['independent_byte_and_typed_table_receipt'],gate.ref(attempt/('sequence'+sid+'.compact.sqlite.storage.json')),receipt[sk]]
  known={v['path']:v for v in pins};files={v['file']['path']:v for v in item['files']};assert len(item['files'])==len(files)==len(known)==13 and set(known)==set(files)
  prior=receipt.get('qualified_file_stat_identities',{})
  for name,pin in known.items():validate_file_proof(files[name],pin,prior.get(name),gate)
 return dict(admitted=True,index_scope='original17_plus0055_actual_sources',all18_original_final_collectors_required=True,current18_file_identities_equal_complete_SHA_index=True,source_maps_not_rewritten=True,new_storage_started=False,numeric_execution=False)

def admit(expected_index_SHA=None):
 gate=load_gate();observed,_=gate.inspect()
 if not observed['all17_plus_baseline_terminal_and_final_collectors']:
  return dict(admitted=False,held='current_source17_original_terminal_and_final_collectors_required',missing=[dict(sequence=r['sequence'],state=r['state'],final_collector_exists=r['final_collector_exists']) for r in observed['rows'] if r['state']!='complete_storage_only' or not r['final_collector_exists']],new_storage_started=False,numeric_execution=False)
 if not INDEX.exists():return dict(admitted=False,held='current17_full_byte_index_not_collected',new_storage_started=False)
 if expected_index_SHA is None:return dict(admitted=False,held='explicit_complete_current_index_SHA_binding_required',new_storage_started=False)
 assert type(expected_index_SHA) is str and len(expected_index_SHA)==64 and sha(INDEX)==expected_index_SHA
 result=validate_index(json.loads(INDEX.read_bytes()),observed,gate);result['complete_current_index']=gate.ref(INDEX);return result
