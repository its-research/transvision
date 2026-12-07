"""Prepare original0072 full checks; no staging, execution or inferred permission."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,re,shutil
HERE=Path(__file__).resolve().parent;P=HERE.parent
OLD=P/'teacher1337-sequence0029-complete-numeric-preparation-20261030'
STORAGE=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0072'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def ref(p):return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def replace_code(s):
 s=s.replace('0029','0072');s=re.sub(r'\b3351\b','6397',s);s=re.sub(r'\b178\b','143',s);s=re.sub(r'\b23796\b','18468',s);s=s.replace("len(report['tables'])==324","len(report['tables'])==519");s=s.replace("assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==7221600256", "assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==contract['original_database']['bytes']");s=s.replace("assert report['output_bytes']==sealed['decoded_bytes']==1620738048", "assert report['output_bytes']==sealed['decoded_bytes']==contract['resources']['expected_decoded_scratch_bytes']");s=s.replace('max_scratch_bytes=2 * 1024**3', "max_scratch_bytes=contract['resources']['scratch_identity_max_bytes']");return s
old=json.loads((OLD/'first0029-complete-cache-candidate-contract.json').read_bytes());stage=json.loads((OLD/'candidate-stage-manifest.json').read_bytes())
assert sha(OLD/'first0029-complete-cache-candidate-contract.json')=='4ac1c1ad8e5bdf7e536a6534e708c5c85e16a21ae8fc4dcef5a7e683c07182e8'
prep=json.loads((STORAGE/'preparation.json').read_bytes());follow=json.loads((STORAGE/'complete-storage-qualified-followup.json').read_bytes());terminal=json.loads(Path(prep['source_receipt']['path']).read_bytes())
assert follow['sequence']=='0072' and follow['all_schema_witness_key_order_and_original_witness_bytes_verified']
assert follow['witnesses']==18468 and follow['nonwitness_typed_tables']==519
assert json.loads((STORAGE/'attempt-once/actual-exit.json').read_bytes())['exit_code']==0
assert ref(Path(prep['source_receipt']['path']))==prep['source_receipt']
assert terminal['contract']['rank']==3 and terminal['result']['whole_archive_proof']['all_original_file_members_SHA_passed']==42
contract=copy.deepcopy(old);contract.update(kind='real_teacher_sequence0072_payload_cache_first_numeric_contract_v1',sequence_id='0072',expected_events=143,expected_factor_rows=6397,artifact='replay-rank3',archive_bytes=terminal['contract']['registered_archive_bytes'],archive_sha256=terminal['contract']['registered_archive_sha256'],original_files=prep['original_files'],original_database=prep['database'])
for key,pin in old['metadata'].items():
 source=OLD/pin['name']
 if key=='source_preparation':source=STORAGE/'preparation.json'
 elif key=='source_terminal':source=Path(prep['source_receipt']['path'])
 elif key=='storage':source=STORAGE/'attempt-once/sequence0072.compact.sqlite.storage.json'
 elif key=='sealed':source=STORAGE/'attempt-once/sealed-compact-full-byte-readback.json'
 elif key=='independent_storage':source=STORAGE/'attempt-once/independent-storage-readback.json'
 else:assert sha(source)==pin['sha256']
 dest=HERE/pin['name'];shutil.copyfile(source,dest);contract['metadata'][key]=dict(name=dest.name,bytes=dest.stat().st_size,sha256=sha(dest))
s=replace_code((OLD/'batch_source_admission.py').read_text()).replace('rank4','rank3').replace('rank-4/','rank-3/').replace("batch['rank'] == 4","batch['rank'] == 3").replace("batch['all_original_file_members_to_verify'] == 42","batch['all_original_file_members_to_verify'] == 42").replace("batch['all_original_directory_members_to_verify'] == 5","batch['all_original_directory_members_to_verify'] == 7")
s=s.replace("batch['selected_member_count'] == 35","batch['selected_member_count'] == 28")
helper=HERE/'batch_source_admission.py';helper.write_text(s);contract['reader_sources'][helper.name]=dict(name=helper.name,bytes=helper.stat().st_size,sha256=sha(helper))
runner=HERE/'run_first0072_complete_cache_candidate.py';runner.write_text(replace_code((OLD/'run_first0029_complete_cache_candidate.py').read_text()));contract['runner']=dict(name=runner.name,bytes=runner.stat().st_size,sha256=sha(runner))
preflight=HERE/'preflight_first0072_complete_cache_candidate.py';preflight.write_text(replace_code((OLD/'preflight_first0029_complete_cache_candidate.py').read_text()))
for file in [helper,runner,preflight]:compile(file.read_bytes(),str(file),'exec')
# The frozen six-oracle call and every factor expression remain identical.
def function(text,name):return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
def calls(text):return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify_sequence']
assert calls(runner.read_text())==calls((OLD/old['runner']['name']).read_text())
assert function(runner.read_text().replace('0072','0029').replace('6397','3351'),'independent_original_factors')==function((OLD/old['runner']['name']).read_text(),'independent_original_factors')
for name in ['full_inputs','runtime_contract']:assert function(runner.read_text(),name)==function((OLD/old['runner']['name']).read_text(),name)
schedule=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json');assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e';events=json.loads(schedule.read_bytes());contract['factor_origin_us']=events['origin_us_by_sequence']['0072'];selected=[e for e in events['events'] if e['sequence_id']=='0072'];assert len(selected)==143
plan=next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'));plan_json=json.loads(Path(plan['path']).read_bytes());assert sha(plan['path'])==plan['sha256'];assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==plan_json['events_sha256']
contract['resources']['expected_decoded_scratch_bytes']=follow['compact_bytes'];contract['resources']['scratch_identity_max_bytes']=follow['compact_bytes'];assert follow['compact_bytes']==contract['resources']['scratch_identity_max_bytes']
contract['scope']='Preparation only: original0072 189events,3679factor rows, six frozen independent oracles; semantic1e-8/factor1e-4. No staging or numerical authority inferred.'
chain=contract['verification_source_chain'];chain.pop('complete0029_source_storage_proof_SHA');chain['complete0072_source_storage_proof_SHA']=sha(STORAGE/'attempt-once/independent-storage-readback.json');chain['transport_proofs_scope']='Prior0030Mac and0032Linux exact-byte controls for unchanged reader;0072 must independently reread all26835 own witnesses and394 typed tables before numerical checks.'
contract_path=HERE/'first0072-complete-cache-candidate-contract.json';dump(contract_path,contract)
files=[]
for row in stage['files']:
 if row['name'].startswith('runtime/'):
  src=helper if row['name'].endswith('batch_source_admission.py') else Path(row['source']);files.append(dict(source=str(src),name=row['name'],bytes=src.stat().st_size,sha256=sha(src)))
for file in [runner,contract_path,preflight]+[HERE/v['name'] for v in contract['metadata'].values()]:files.append(dict(source=str(file),name=file.name,bytes=file.stat().st_size,sha256=sha(file)))
gzip=STORAGE/'attempt-once/sequence0072.compact.sqlite.gz';assert sha(gzip)==follow['stored_SHA'];files.append(dict(source=str(gzip),name='sample/sequence-0.compact.sqlite.gz',bytes=follow['stored_bytes'],sha256=follow['stored_SHA']))
for name in ['plan.json','receipt.json']:
 row=next(x for x in prep['original_files'] if x['archive_member'].endswith('/'+name));assert sha(row['path'])==row['sha256'];files.append(dict(source=row['path'],name='sample/'+name,bytes=row['bytes'],sha256=row['sha256']))
assert len(files)==len({r['name'] for r in files})==19
m=dict(kind='teacher1337_0072_full_numeric_preparation_only_v1',sequence='0072',seed=1337,total_bytes=sum(r['bytes'] for r in files),files=files,storage_followup=ref(STORAGE/'complete-storage-qualified-followup.json'),original_runner=stage['original_runner'],six_oracle_call_AST_unchanged=True,factor_function_AST_unchanged_after_sequence_and_count_substitution=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],cross_host_staging_executed=False,numerical_execution=False,execution_authorized_by_this_record=False,new_GPU_CPU_RAM_thread_affinity_limits=False)
dump(HERE/'candidate-stage-manifest.json',m)
print(json.dumps(dict(sequence='0072',stage_files=19,stage_bytes=m['total_bytes'],events=143,factor_rows=6397,source_rank=3,source_files=42,source_directories=7,numeric_execution=False)))
