"""Pure final-evidence gate; never runs a model, oracle, SDK or HTTP request.

Inputs must first be read in full against actual registered size/SHA. This
checks the original worker reader's complete report chain, not Task status alone.
"""
from pathlib import PurePosixPath
import hashlib,json

ENTRY_SHA='f50586f20c6ab11e834de2484df309309ef83991930c4b12a39daba4b3efd1a0'
PRODUCER_SHA='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
ACTUAL_MANIFEST_SHA='dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
ROUTE_SHA='8abfa79cf6b8e09d76acb32312c6c09ca71ea7fcd54b62296666d2603a10535a'
UNITS_SHA='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
SCOPE='/Volumes/Data/test/recover-before-fuse/unit6-independent-native-disk-once-20261103/'
OUT='verification/collection/independent-output-prefilter/'
KINDS={'raw','factors','structure','causal','fresh_state','conditional_action_search'}

def digest(raw):return hashlib.sha256(raw).hexdigest()
def key(relative):return 'independent-'+relative.replace('/','--')

def validate(*,task_id,producer_id,actual_entry_source,actual_producer_source,
             registered_artifact_bytes,execution_units_raw,original_source_manifest_raw,delta_manifest_raw):
 assert digest(actual_entry_source)==ENTRY_SHA and digest(actual_producer_source)==PRODUCER_SHA
 assert digest(execution_units_raw)==UNITS_SHA
 assert digest(original_source_manifest_raw)=='ece23a7afe2061b265b2b61078f7f18e527452fd8d1fbd89e6098a7bc948998f'
 assert digest(delta_manifest_raw)=='3ca04146e350d575cca17bb7b6d391b21e561e61e7b3a787dc90157f6472e31c'
 original=json.loads(original_source_manifest_raw);delta=json.loads(delta_manifest_raw);frozen_source_files={}
 for r in original['files']+original['external_payloads']+delta['files']:
  path='/Volumes/Data/test/recover-before-fuse/'+r['relative_to_namespace']
  if path in frozen_source_files:assert frozen_source_files[path]['bytes']==r['bytes'] and frozen_source_files[path]['sha256']==r['sha256']
  frozen_source_files[path]=r
 unit=json.loads(execution_units_raw)['units'][6]
 assert unit['seed']==1337 and unit['events']==304 and unit['expected_original_factor_rows']==38754
 raw=registered_artifact_bytes
 inventory=json.loads(raw['retained-native-full-SHA-inventory'])
 assert inventory['original_artifact_server_payloads_preserved'] is True and inventory['automatic_retry'] is False
 files={};keys=set()
 for row in inventory['files']:
  rel=row['relative_path'];path=PurePosixPath(rel)
  assert not path.is_absolute() and '..' not in path.parts and str(path)==rel
  assert rel not in files and key(rel) not in keys
  assert row['retained_native_path']==SCOPE+rel
  assert type(row['bytes']) is int and row['bytes']>=0
  assert len(row['sha256'])==64 and all(c in '0123456789abcdef' for c in row['sha256'])
  files[rel]=row;keys.add(key(rel))
 for rel,row in files.items():
  if key(rel) in raw:
   assert len(raw[key(rel)])==row['bytes'] and digest(raw[key(rel)])==row['sha256']
 def record(rel):
  row=files[rel];body=raw[key(rel)]
  assert len(body)==row['bytes'] and digest(body)==row['sha256']
  return json.loads(body)
 api=record('API-terminal.json')
 assert api['task_id']==task_id and api['producer_task_id']==producer_id
 assert 'failure' not in api and api['original_six_checks_and_terminal_SHA_passed'] is True
 assert api['automatic_retry'] is False and api['full81_accepted'] is False
 assert api['source_or_failed_data_deleted'] is False
 completed=record('verification/authorized-unit6-complete.json')
 assert completed['task_id']==producer_id and completed['full81_accepted'] is False and completed['full_A_K_complete'] is False
 terminal_rel=OUT+'unit6-six-checks-terminal-full-readback.json'
 assert completed['final_receipt']==SCOPE+terminal_rel
 assert completed['sha256']==api['final_receipt_sha256']==files[terminal_rel]['sha256']
 proof=record(terminal_rel);summary=record(OUT+'unit6-six-checks-summary.json');binding=record(OUT+'binding.json')
 assert proof['unit_index']==summary['unit_index']==6 and proof['seed']==unit['seed']
 assert proof['sequence_id']==unit['sequence_id'] and proof['delay_us']==unit['delay_us']
 assert proof['events']==summary['events']==304 and proof['factor_rows']==summary['factor_rows']==38754
 assert proof['observed_supervisor_exit_code']==0
 assert proof['complete_unit6_six_independent_checks_passed'] is True
 assert proof['exact_full81_per_case_assertions_passed'] is True
 assert proof['first_attempt_no_failed_prediction_prefix'] is True and proof['source_chain_not_rewritten'] is True
 assert proof['explicit_Linux_runtime_route_sha256']==ROUTE_SHA
 assert binding['entry_sha256']=='778633e78091148792492c1237fc7417032a700839171092c2071da85061cbc1'
 assert proof['original_terminal_reader_sha256']=='6802773c74510a32277ab377b4f6afcf1fc4b6435c85b1331e4a98ec3e5d3575'
 assert proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
 for name in ['full81_accepted','independent_metrics_complete','formal_same_resource_comparison','full_A_K_complete','teacher_modified','source_data_deleted']:assert proof[name] is False
 assert proof['actual_production_runtime_manifest_sha256']==summary['actual_production_runtime_manifest_sha256']==binding['actual_production_runtime_manifest_sha256']==ACTUAL_MANIFEST_SHA
 assert proof['database']['sha256']==summary['database_sha256']==binding['database_sha256']
 assert proof['database']['path'].startswith(SCOPE)
 db=files[proof['database']['path'][len(SCOPE):]];assert db['bytes']>0 and db['sha256']==proof['database']['sha256']
 assert summary['all_six_independent_checks_and_original_per_case_assertions_passed'] is True and set(summary['reports'])==KINDS
 seen=set()
 for kind,r in summary['reports'].items():
  assert r['path'].startswith(SCOPE);rel=r['path'][len(SCOPE):]
  assert files[rel]['bytes']==r['bytes'] and files[rel]['sha256']==r['sha256']
  record(rel);seen.add(kind)
 assert seen==KINDS
 assert record(OUT+'terminal.json')['failure'] is None
 join=record(OUT+'strict-case-join.json');assert all(join['counts'][k]==v for k,v in dict(cases=1,events=304,rows=38754).items())
 assert files[OUT+'strict-case-join.json']['sha256']==summary['strict_per_case_join_sha256']
 index=record(OUT+'strict-case-index.json');assert len(index['cases'])==1
 assert index['cases'][0]==proof['complete_case_for_future_full81_join']
 case=index['cases'][0]
 assert case['seed']==unit['seed'] and case['sequence_id']==unit['sequence_id'] and case['delay_us']==unit['delay_us']
 assert case['database']==proof['database']
 for kind,r in summary['reports'].items():assert case[kind]['path']==r['path'] and case[kind]['sha256']==r['sha256']
 paths=[r['path'] for r in proof['complete_SHA_readback']];assert len(paths)==len(set(paths))
 required={r['path'] for r in summary['reports'].values()}|{SCOPE+OUT+n for n in ['binding.json','terminal.json','unit6-six-checks-summary.json','strict-case-index.json','strict-case-join.json']}|{SCOPE+OUT+k+'.log' for k in KINDS}|{SCOPE+'verification/collection/candidate-production-readback-assessment.json'}
 assert required<=set(paths)
 for r in proof['complete_SHA_readback']:
  if r['path'].startswith(SCOPE):
   rel=r['path'][len(SCOPE):];assert files[rel]['bytes']==r['bytes'] and files[rel]['sha256']==r['sha256']
  else:
   source=frozen_source_files[r['path']];assert source['bytes']==r['bytes'] and source['sha256']==r['sha256']
 return dict(task_id=task_id,producer_task_id=producer_id,complete_registered_six_report_chain_passed=True,unit_index=6,events=304,factor_rows=38754,complete_case=proof['complete_case_for_future_full81_join'],full81_accepted=False,independent_metrics_complete=False,formal_same_resource_comparison=False,full_A_K_complete=False)
