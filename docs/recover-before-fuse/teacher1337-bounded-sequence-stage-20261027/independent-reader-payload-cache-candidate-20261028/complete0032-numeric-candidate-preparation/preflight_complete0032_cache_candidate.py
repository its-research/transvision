"""Sources/input/model constructor only; never call any numeric oracle."""
from pathlib import Path
import importlib.util,json,hashlib,sys
P=Path('/job')
spec=importlib.util.spec_from_file_location('prepared_original_teacher0032_entry',Path('/candidate/run_complete0032_payload_cache_candidate.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
contract=m.pinned_json(Path('/candidate/complete0032-payload-cache-candidate-contract.json'),sys.argv[1])
assert contract['sequence_id']=='0032' and contract['expected_events']==138
assert m.sha(Path('/candidate')/contract['runner']['name'])==contract['runner']['sha256']
docs={name:m.pinned_json(P/spec['name'],spec['sha256']) for name,spec in contract['metadata'].items()}
for name,pin in docs['sources']['files'].items():
 f=m.ordinary(m.R/name);assert f.stat().st_size==pin['bytes'] and m.sha(f)==pin['sha256']
for name,pin in contract['reader_sources'].items():
 f=m.ordinary(Path('/runtime')/name);assert f.stat().st_size==pin['bytes'] and m.sha(f)==pin['sha256']
m.full_inputs(m.R,Path('/inputs'),contract['input_manifest_sha256'],lambda value:None)
folder=m.R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
sys.path.insert(0,str(folder));s=importlib.util.spec_from_file_location('preflight_frozen_acceptor',folder/'accept_final_refit_capacity_teacher.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
driver,refs=a.modules()
assert refs['fresh'].ATOL==refs['fresh'].RTOL==refs['cache203'].ATOL==refs['cache203'].RTOL==1e-8
checkpoint=m.R/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
admission=refs['cache203'].CacheAdmission(1337,checkpoint)
assert admission.binding==docs['constructor']['binding']
source=docs['source_bytes'];plan=m.pinned_json('/sample/plan.json',source['files']['plan.json']['sha256']);receipt=m.pinned_json('/sample/receipt.json',source['files']['receipt.json']['sha256'])
assert receipt['completed_events']==plan['expected_events']==138 and plan['expected_sequences']==['0032']
events=admission.events['0032'];assert len(events)==138
assert hashlib.sha256(json.dumps(events,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==plan['events_sha256']
assert plan['model_binding']['checkpoint_sha256']==admission.binding['checkpoint_sha256']
assert plan['model_binding']['model_sha256']==admission.binding['final_model_sha256'] and plan['cache_sha256']==admission.binding['cache_manifest_sha256']
assert m.sha('/sample/sequence-0.compact.sqlite.gz')==docs['sealed']['stored_sha256']
assert 'torch' not in sys.modules
print(json.dumps({'sequence':'0032','events':len(events),'original_input_files_current_SHA':32692,'frozen_oracle_sources_current_SHA':len(docs['sources']['files']),'actual_model_cache_constructor_binding_passed':True,'whole_schedule_order_and_SHA_passed':True,'stored_compact_SHA_passed':True,'resources':m.runtime_contract(),'numeric_oracle_called':False,'model_forward_executed':False,'scratch_database_created':False,'full46_accepted':False}))
