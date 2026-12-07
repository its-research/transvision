"""Prepare0056 from SHA-bound qualified input, without staging or numerical calls."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,re,shutil
HERE=Path(__file__).resolve().parent;P=HERE.parent
OLD=P/'teacher1337-sequence0029-complete-numeric-preparation-20261030'
STORAGE=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0056'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def ref(p):return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
old=json.loads((OLD/'first0029-complete-cache-candidate-contract.json').read_bytes());stage=json.loads((OLD/'candidate-stage-manifest.json').read_bytes())
assert sha(OLD/'first0029-complete-cache-candidate-contract.json')=='4ac1c1ad8e5bdf7e536a6534e708c5c85e16a21ae8fc4dcef5a7e683c07182e8'
prep=json.loads((STORAGE/'preparation.json').read_bytes());follow=json.loads((STORAGE/'complete-storage-qualified-followup.json').read_bytes());terminal=json.loads(Path(prep['source_receipt']['path']).read_bytes())
assert follow['sequence']=='0056' and follow['all_schema_witness_key_order_and_original_witness_bytes_verified']
assert prep['events']==188 and prep['expected_factor_rows_not_executed']==4964
assert follow['witnesses']==29442 and follow['nonwitness_typed_tables']==569
assert json.loads((STORAGE/'attempt-once/actual-exit.json').read_bytes())['exit_code']==0
assert ref(Path(prep['source_receipt']['path']))==prep['source_receipt']
assert terminal['contract']['rank']==4 and terminal['result']['whole_archive_proof']['all_original_file_members_SHA_passed']==42
assert terminal['contract']['all_original_directory_members_to_verify']==7 and terminal['contract']['selected_member_count']==35
oldsealed=json.loads((OLD/'sealed.json').read_bytes())
def replace_code(source):
 # Protect all64hex SHA literals from accidental sequence/count replacement.
 frozen=[]
 def mask(m):frozen.append(m.group());return '__PIN_SHA_%d__'%(len(frozen)-1)
 s=re.sub(r'\b[0-9a-f]{64}\b',mask,source)
 s=s.replace('0029','0056')
 s=s.replace('actual original rank3 batch accepted','actual original rank4 batch accepted')
 for a,b in [(3351,4964),(178,188),(23796,29442),(324,569)]:s=re.sub(r'\b'+str(a)+r'\b',str(b),s)
 s=s.replace("assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==7221600256", "assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==contract['original_database']['bytes']")
 s=s.replace("assert report['output_bytes']==sealed['decoded_bytes']==1620738048", "assert report['output_bytes']==sealed['decoded_bytes']==contract['resources']['expected_decoded_scratch_bytes']")
 s=s.replace('max_scratch_bytes=2 * 1024**3',"max_scratch_bytes=contract['resources']['scratch_identity_max_bytes']")
 substitutions={old['original_database']['sha256']:prep['database']['sha256'],oldsealed['decoded_sha256']:follow['compact_SHA']}
 for i,value in enumerate(frozen):s=s.replace('__PIN_SHA_%d__'%i,substitutions.get(value,value))
 return s
contract=copy.deepcopy(old);contract.update(kind='real_teacher_sequence0056_payload_cache_first_numeric_contract_v1',sequence_id='0056',expected_events=188,expected_factor_rows=4964,artifact='replay-rank4',archive_bytes=terminal['contract']['registered_archive_bytes'],archive_sha256=terminal['contract']['registered_archive_sha256'],original_files=prep['original_files'],original_database=prep['database'])
for key,pin in old['metadata'].items():
 source=OLD/pin['name']
 if key=='source_preparation':source=STORAGE/'preparation.json'
 elif key=='source_terminal':source=Path(prep['source_receipt']['path'])
 elif key=='storage':source=STORAGE/'attempt-once/sequence0056.compact.sqlite.storage.json'
 elif key=='sealed':source=STORAGE/'attempt-once/sealed-compact-full-byte-readback.json'
 elif key=='independent_storage':source=STORAGE/'attempt-once/independent-storage-readback.json'
 else:assert sha(source)==pin['sha256']
 dest=HERE/pin['name'];shutil.copyfile(source,dest);contract['metadata'][key]=dict(name=dest.name,bytes=dest.stat().st_size,sha256=sha(dest))
helper=HERE/'batch_source_admission.py';helper.write_text(replace_code((OLD/'batch_source_admission.py').read_text()));contract['reader_sources'][helper.name]=dict(name=helper.name,bytes=helper.stat().st_size,sha256=sha(helper))
runner=HERE/'run_first0056_complete_cache_candidate.py';runner.write_text(replace_code((OLD/'run_first0029_complete_cache_candidate.py').read_text()));contract['runner']=dict(name=runner.name,bytes=runner.stat().st_size,sha256=sha(runner))
preflight=HERE/'preflight_first0056_complete_cache_candidate.py';preflight.write_text(replace_code((OLD/'preflight_first0029_complete_cache_candidate.py').read_text()))
for name in ['control_first0029_once.py','collect_first0029_once.py','check_source_binding_controls.py','check_once_control_and_collection.py']:
 dest=HERE/name.replace('0029','0056');dest.write_text(replace_code((OLD/name).read_text()))
def body(text,name):return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
def calls(text):return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify_sequence']
assert calls(runner.read_text())==calls((OLD/old['runner']['name']).read_text())
assert body(runner.read_text().replace('0056','0029').replace('4964','3351'),'independent_original_factors')==body((OLD/old['runner']['name']).read_text(),'independent_original_factors')
for name in ['full_inputs','runtime_contract']:assert body(runner.read_text(),name)==body((OLD/old['runner']['name']).read_text(),name)
schedule=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json');assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e';events=json.loads(schedule.read_bytes());contract['factor_origin_us']=events['origin_us_by_sequence']['0056'];selected=[e for e in events['events'] if e['sequence_id']=='0056'];assert len(selected)==188
plan=next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'));plan_json=json.loads(Path(plan['path']).read_bytes());assert sha(plan['path'])==plan['sha256'];assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==plan_json['events_sha256']
contract['resources']['expected_decoded_scratch_bytes']=follow['compact_bytes'];contract['resources']['scratch_identity_max_bytes']=follow['compact_bytes']
contract['scope']='Preparation only: original0056 188events,4964factor rows,six frozen independent oracles;semantic1e-8/factor1e-4. No staging or numerical execution from this record.'
chain=contract['verification_source_chain'];chain.pop('complete0029_source_storage_proof_SHA');chain['complete0056_source_storage_proof_SHA']=sha(STORAGE/'attempt-once/independent-storage-readback.json');chain['transport_proofs_scope']='Prior0030Mac and0032Linux exact-byte controls for unchanged reader;0056 must independently reread all29442 own witnesses and569 typed tables before numerical checks.'
cp=HERE/'first0056-complete-cache-candidate-contract.json';dump(cp,contract)
files=[]
for row in stage['files']:
 if row['name'].startswith('runtime/'):
  src=helper if row['name'].endswith('batch_source_admission.py') else Path(row['source']);files.append(dict(source=str(src),name=row['name'],bytes=src.stat().st_size,sha256=sha(src)))
for f in [runner,cp,preflight]+[HERE/v['name'] for v in contract['metadata'].values()]:files.append(dict(source=str(f),name=f.name,bytes=f.stat().st_size,sha256=sha(f)))
gzip=STORAGE/'attempt-once/sequence0056.compact.sqlite.gz';assert sha(gzip)==follow['stored_SHA'];files.append(dict(source=str(gzip),name='sample/sequence-0.compact.sqlite.gz',bytes=follow['stored_bytes'],sha256=follow['stored_SHA']))
for name in ['plan.json','receipt.json']:
 row=next(x for x in prep['original_files'] if x['archive_member'].endswith('/'+name));assert sha(row['path'])==row['sha256'];files.append(dict(source=row['path'],name='sample/'+name,bytes=row['bytes'],sha256=row['sha256']))
assert len(files)==len({r['name'] for r in files})==19
m=dict(kind='teacher1337_0056_full_numeric_preparation_only_v1',sequence='0056',seed=1337,total_bytes=sum(r['bytes'] for r in files),files=files,storage_followup=ref(STORAGE/'complete-storage-qualified-followup.json'),original_runner=stage['original_runner'],six_oracle_call_AST_unchanged=True,factor_function_AST_unchanged_after_sequence_and_count_substitution=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],cross_host_staging_executed=False,numerical_execution=False,execution_authorized_by_this_record=False,new_GPU_CPU_RAM_thread_affinity_limits=False)
dump(HERE/'candidate-stage-manifest.json',m)
for f in HERE.glob('*.py'):ast.parse(f.read_text())
print(json.dumps(dict(sequence='0056',stage_files=19,stage_bytes=m['total_bytes'],events=188,factor_rows=4964,physical_decoded_bytes=follow['compact_bytes'],numeric_execution=False)))
