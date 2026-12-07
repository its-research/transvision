from pathlib import Path
import ast,copy,datetime,hashlib,json,re,shutil
P=Path('docs/recover-before-fuse/paper-readiness-replan-20261029').resolve()
OLD=P/'teacher1337-sequence0094-complete-numeric-preparation-20261030'
NEW=P/'teacher1337-sequence0008-complete-numeric-preparation-20261030';NEW.mkdir(exist_ok=False)
S=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0008'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
prep=json.loads((S/'preparation.json').read_bytes());done=json.loads((S/'complete-storage-qualified-followup.json').read_bytes());assert done['all_schema_witness_key_order_and_original_witness_bytes_verified'] and not done['new_numerical_acceptance']
assert (prep['events'],prep['expected_factor_rows_not_executed'],done['witnesses'],done['nonwitness_typed_tables'])==(196,10579,18915,574)
old=json.loads((OLD/'first0094-complete-cache-candidate-contract.json').read_bytes());stage=json.loads((OLD/'candidate-stage-manifest.json').read_bytes())
assert sha(OLD/old['runner']['name'])==old['runner']['sha256']
c=copy.deepcopy(old);c.update(kind='real_teacher_sequence0008_payload_cache_first_numeric_contract_v1',sequence_id='0008',expected_events=196,expected_factor_rows=10579,original_database=prep['database'],original_files=prep['original_files'])
terminal=json.loads(Path(prep['source_receipt']['path']).read_bytes());assert terminal['contract']['rank']==5 and terminal['contract']['selected_member_count']==28
c.update(artifact='replay-rank5',archive_bytes=terminal['contract']['registered_archive_bytes'],archive_sha256=terminal['contract']['registered_archive_sha256'])
for key,pin in old['metadata'].items():
 src=OLD/pin['name']
 if key=='source_preparation':src=S/'preparation.json'
 elif key=='source_terminal':src=Path(prep['source_receipt']['path'])
 elif key=='storage':src=S/'attempt-once/sequence0008.compact.sqlite.storage.json'
 elif key=='sealed':src=S/'attempt-once/sealed-compact-full-byte-readback.json'
 elif key=='independent_storage':src=S/'attempt-once/independent-storage-readback.json'
 else:assert sha(src)==pin['sha256']
 dst=NEW/pin['name'];shutil.copyfile(src,dst);c['metadata'][key]=dict(name=dst.name,bytes=dst.stat().st_size,sha256=sha(dst))
def transform(s):
 pins=[]
 def protect(m):pins.append(m.group());return '__FROZEN_SHA_%d__'%(len(pins)-1)
 s=re.sub(r'\b[0-9a-f]{64}\b',protect,s)
 s=s.replace('0094','0008')
 for a,b in [(198,196),(11314,10579),(19356,18915),(934,574),(2147856384,done['compact_bytes'])]:s=re.sub(r'\b'+str(a)+r'\b',str(b),s)
 for i,v in enumerate(pins):s=s.replace('__FROZEN_SHA_%d__'%i,v)
 return s
names=['batch_source_admission.py','run_first0094_complete_cache_candidate.py','preflight_first0094_complete_cache_candidate.py','control_first0094_once.py','collect_first0094_once.py','check_source_binding_controls.py','check_once_control_and_collection.py','check_actual_storage_and_model_source.py']
for name in names:
 dst=NEW/name.replace('0094','0008');dst.write_text(transform((OLD/name).read_text()))
controller=NEW/'control_first0008_once.py';s=controller.read_text();assert s.count('needed=1620738048+8*1024**3')==1
s=s.replace('needed=1620738048+8*1024**3',"needed=manifest['expected_decoded_scratch_bytes']+8*1024**3")
s=s.replace("assert c['sequence_id']=='0008' and c['expected_events']==196", "assert c['sequence_id']=='0008' and c['expected_events']==196\nassert c['resources']['expected_decoded_scratch_bytes']==manifest['expected_decoded_scratch_bytes']")
controller.write_text(s)
check=NEW/'check_actual_storage_and_model_source.py';s=check.read_text().replace('max_scratch_bytes=2*1024**3','max_scratch_bytes=cap_value-1').replace('old2GiB boundary unexpectedly admitted file','one-byte-short file boundary unexpectedly admitted file').replace('old2GiB_file_cap_rejected_before_decompression','one_byte_short_file_cap_rejected_before_decompression');check.write_text(s)
for file in ['batch_source_admission.py']:
 q=NEW/file;c['reader_sources'][file]=dict(name=file,bytes=q.stat().st_size,sha256=sha(q))
runner=NEW/'run_first0008_complete_cache_candidate.py';c['runner']=dict(name=runner.name,bytes=runner.stat().st_size,sha256=sha(runner))
c['resources']['expected_decoded_scratch_bytes']=done['compact_bytes'];c['resources']['scratch_identity_max_bytes']=done['compact_bytes']
c['scope']='Preparation only: original0008 196events,10579factor rows,six frozen independent oracles;semantic1e-8/factor1e-4. No staging or numerical execution from this record.'
chain=c['verification_source_chain'];chain.pop('complete0094_source_storage_proof_SHA');chain['complete0008_source_storage_proof_SHA']=sha(S/'attempt-once/independent-storage-readback.json');chain['transport_proofs_scope']='Prior0030Mac and0032Linux exact-byte controls for unchanged reader;0008 must independently reread all18915 own witnesses and574 typed tables before numerical checks.'
schedule=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json');assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e';sc=json.loads(schedule.read_bytes());selected=[e for e in sc['events'] if e['sequence_id']=='0008'];assert len(selected)==196;c['factor_origin_us']=sc['origin_us_by_sequence']['0008']
plan=next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'));assert sha(plan['path'])==plan['sha256'];actualplan=json.loads(Path(plan['path']).read_bytes());assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==actualplan['events_sha256']
cp=NEW/'first0008-complete-cache-candidate-contract.json';dump(cp,c)
files=[]
for r in stage['files']:
 if r['name'].startswith('runtime/'):
  src=NEW/'batch_source_admission.py' if r['name'].endswith('batch_source_admission.py') else Path(r['source']);files.append(dict(source=str(src),name=r['name'],bytes=src.stat().st_size,sha256=sha(src)))
for q in [runner,cp,NEW/'preflight_first0008_complete_cache_candidate.py']+[NEW/v['name'] for v in c['metadata'].values()]:files.append(dict(source=str(q),name=q.name,bytes=q.stat().st_size,sha256=sha(q)))
gz=S/'attempt-once/sequence0008.compact.sqlite.gz';assert sha(gz)==done['stored_SHA'];files.append(dict(source=str(gz),name='sample/sequence-0.compact.sqlite.gz',bytes=done['stored_bytes'],sha256=done['stored_SHA']))
for name in ['plan.json','receipt.json']:
 r=next(x for x in prep['original_files'] if x['archive_member'].endswith('/'+name));assert sha(r['path'])==r['sha256'];files.append(dict(source=r['path'],name='sample/'+name,bytes=r['bytes'],sha256=r['sha256']))
assert len(files)==19 and len({x['name'] for x in files})==19
m=dict(kind='teacher1337_0008_full_numeric_preparation_only_v1',sequence='0008',seed=1337,total_bytes=sum(x['bytes'] for x in files),files=files,expected_decoded_scratch_bytes=done['compact_bytes'],storage_followup=ref(S/'complete-storage-qualified-followup.json'),original_runner=stage['original_runner'],six_oracle_call_AST_unchanged=True,factor_function_AST_unchanged_after_sequence_and_count_substitution=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],cross_host_staging_executed=False,numerical_execution=False,execution_authorized_by_this_record=False,new_GPU_CPU_RAM_thread_affinity_limits=False)
dump(NEW/'candidate-stage-manifest.json',m)
def function(text,n):return ast.dump(next(q for q in ast.parse(text).body if isinstance(q,ast.FunctionDef) and q.name==n),include_attributes=False)
def six(text):return [ast.dump(q,include_attributes=False) for q in ast.walk(ast.parse(text)) if isinstance(q,ast.Call) and isinstance(q.func,ast.Attribute) and q.func.attr=='verify_sequence']
assert six(runner.read_text())==six((OLD/old['runner']['name']).read_text())
assert function(runner.read_text().replace('0008','0094').replace('10579','11314'),'independent_original_factors')==function((OLD/old['runner']['name']).read_text(),'independent_original_factors')
for name in ['full_inputs','runtime_contract']:assert function(runner.read_text(),name)==function((OLD/old['runner']['name']).read_text(),name)
for q in NEW.glob('*.py'):compile(q.read_text(),str(q),'exec')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0008',events=196,factor_rows=10579,witnesses=18915,typed_tables=574,decoded_bytes=done['compact_bytes'],stage_bytes=m['total_bytes'],stage_files=19,source_template=ref(OLD/'first0094-complete-cache-candidate-contract.json'),new_manifest=ref(NEW/'candidate-stage-manifest.json'),controller_file_identity_size_admission_corrected_from_old1620738048_to_own1911611392=True,original_math_runtime_inputs_and_tolerances_unchanged=True,actual_numeric_or_stage_or_SSH_calls=0,Task_created=False)
dump(NEW/'source-preparation-only.json',record);print(json.dumps(record))
