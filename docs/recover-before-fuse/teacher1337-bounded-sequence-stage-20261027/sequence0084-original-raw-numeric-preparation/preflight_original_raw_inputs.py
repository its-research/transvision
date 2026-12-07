from pathlib import Path
import importlib.util,json,sys
P=Path('/job')
spec=importlib.util.spec_from_file_location('real_raw_source_preflight',P/'run_sequence0084_original_raw_numeric.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c,docs,driver,refs,admission,events,checkpoint=m.prepare(P/'sequence0084-original-raw-numeric-contract.json',sys.argv[1],lambda value:None)
assert 'torch' not in sys.modules
print(json.dumps({'sequence':c['sequence_id'],'events':len(events),'all7_original_source_SHA_passed':True,'all32692_original_input_SHA_passed':True,'all51_original_oracle_sources_SHA_passed':True,'model_cache_constructor_and_complete_event_order_passed':True,'resources':m.runtime_contract(),'CacheAdmission_constructor_executed':True,'numeric_oracle_called':False,'driver_verify_sequence_called':False,'private_database_created':False}))
