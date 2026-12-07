"""Sources/input/model constructor only; never call any numeric oracle."""
from pathlib import Path
import importlib.util,json,hashlib,sys
P=Path('/job')
spec=importlib.util.spec_from_file_location('prepared_original_teacher0010_entry',P/'run_sequence0010_payload_cache_retry.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
contract=m.pinned_json(P/'sequence0010-payload-cache-retry-contract.json',sys.argv[1])
assert contract['sequence_id']=='0010' and contract['expected_events']==124
assert m.sha(P/contract['runner']['name'])==contract['runner']['sha256']
docs={name:m.pinned_json(P/spec['name'],spec['sha256']) for name,spec in contract['metadata'].items()}
for name,pin in docs['sources']['files'].items():
 f=m.ordinary(m.R/name);assert f.stat().st_size==pin['bytes'] and m.sha(f)==pin['sha256']
for name,pin in contract['reader_sources'].items():
 f=m.ordinary(Path('/runtime')/name);assert f.stat().st_size==pin['bytes'] and m.sha(f)==pin['sha256']
m.full_inputs(m.R,Path('/inputs'),contract['input_manifest_sha256'],lambda value:None)
folder=m.R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
sys.path.insert(0,str(folder));s=importlib.util.spec_from_file_location('preflight_frozen_acceptor',folder/'accept_final_refit_capacity_teacher.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
driver,refs=a.modules()
candidate,binding=m.load_structural_candidate(contract,refs['trajectory'].numeric)
control_path=Path('/runtime')/'validate_runtime_synthetic.py'
spec=importlib.util.spec_from_file_location('same_runtime_synthetic_jumps_control',control_path)
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
synthetic=control.validate(refs['trajectory'].numeric,candidate,binding,Path('/runtime')/'synthetic_tree_fixture.py',contract['optimization_sources']['synthetic_tree_fixture.py']['sha256'])
assert synthetic['synthetic_candidate_checks_passed']
assert refs['fresh'].ATOL==refs['fresh'].RTOL==refs['cache203'].ATOL==refs['cache203'].RTOL==1e-8
checkpoint=m.R/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
admission=refs['cache203'].CacheAdmission(1337,checkpoint)
assert admission.binding==docs['constructor']['binding']
sys.path.insert(0,'/runtime')
from verify0010_source_binding import verify
source_files=verify(docs['source_bytes'],docs['current_source_readback'],docs['storage'],docs['sealed'])
plan=m.pinned_json('/sample/plan.json',source_files['plan.json']['sha256']);receipt=m.pinned_json('/sample/receipt.json',source_files['receipt.json']['sha256'])
assert receipt['completed_events']==plan['expected_events']==124 and plan['expected_sequences']==['0010']
events=admission.events['0010'];assert len(events)==124
assert hashlib.sha256(json.dumps(events,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==plan['events_sha256']
assert plan['model_binding']['checkpoint_sha256']==admission.binding['checkpoint_sha256']
assert plan['model_binding']['model_sha256']==admission.binding['final_model_sha256'] and plan['cache_sha256']==admission.binding['cache_manifest_sha256']
assert m.sha('/sample/sequence-0.compact.sqlite.gz')==docs['sealed']['stored_sha256']
assert 'torch' not in sys.modules
factor=Path('/factor-source');reference=Path('/reference')
assert m.sha(factor/'runner.py')==contract['factor_wrapper_SHA'] and m.sha(factor/'frozen-factor-collector.py')==contract['factor_source_SHA']
spec=importlib.util.spec_from_file_location('factor_source_only_preflight',factor/'runner.py');factor_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(factor_module)
_,function_SHA=factor_module.frozen_factor(factor/'frozen-factor-collector.py');assert function_SHA==contract['factor_function_source_SHA']
for name,pin in contract['factor_reference_receipts'].items():assert m.sha(reference/name)==pin
reference_manifest=json.loads((reference/'reference-manifest.json').read_bytes());assert reference_manifest['assets']==contract['factor_reference_assets']
counts={}
for asset in reference_manifest['assets']:
    file=reference/(asset['key']+'.jsonl');assert file.stat().st_size==asset['bytes'] and m.sha(file)==asset['sha256']
    with file.open('rb') as stream:
        for line in stream:
            row=json.loads(line);sid=row['sequence_id'];assert row['row']==counts.get(sid,0);counts[sid]=row['row']+1
assert len(counts)==46 and sum(counts.values())==229212 and counts['0010']==2003
assert plan['model_binding']['model_sha256']==contract['factor_native_model_binding']['model_sha256']
assert plan['model_binding']['checkpoint_sha256']==contract['factor_native_model_binding']['checkpoint_sha256']
print(json.dumps({'sequence':'0010','events':len(events),'original_input_files_current_SHA':32692,'frozen_oracle_sources_current_SHA':len(docs['sources']['files']),'actual_model_cache_constructor_binding_passed':True,'whole_schedule_order_and_SHA_passed':True,'stored_compact_SHA_passed':True,'resources':m.runtime_contract(),'real_sequence_numeric_oracle_called':False,'candidate_synthetic_control':synthetic,'model_forward_executed':False,'scratch_database_created':False,'full46_accepted':False}))
