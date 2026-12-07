"""Unused0062 first-full entry preparation from qualified storage; no SSH or numeric calls."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,re,shutil
P=Path(__file__).resolve().parent.parent;OLD=P/'teacher1337-sequence0008-complete-numeric-preparation-20261030';NEW=Path(__file__).resolve().parent
S=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0062'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
prep=json.loads((S/'preparation.json').read_bytes());done=json.loads((S/'complete-storage-qualified-followup.json').read_bytes())
assert done['all_schema_witness_key_order_and_original_witness_bytes_verified'] and done['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and not done['new_numerical_acceptance']
assert (prep['events'],prep['expected_factor_rows_not_executed'],done['witnesses'],done['nonwitness_typed_tables'],done['compact_bytes'])==(182,7119,22854,214,1706647552)
old=json.loads((OLD/'first0008-complete-cache-candidate-contract.json').read_bytes());stage=json.loads((OLD/'candidate-stage-manifest.json').read_bytes())
assert sha(OLD/old['runner']['name'])==old['runner']['sha256']
c=copy.deepcopy(old);c.update(kind='real_teacher_sequence0062_payload_cache_first_numeric_contract_v1',sequence_id='0062',expected_events=182,expected_factor_rows=7119,original_database=prep['database'],original_files=prep['original_files'])
terminal=json.loads(Path(prep['source_receipt']['path']).read_bytes());assert terminal['contract']['rank']==7 and terminal['contract']['selected_member_count']==35
c.update(artifact='replay-rank7',archive_bytes=terminal['contract']['registered_archive_bytes'],archive_sha256=terminal['contract']['registered_archive_sha256'])
for key,pin in old['metadata'].items():
 src=OLD/pin['name']
 if key=='source_preparation':src=S/'preparation.json'
 elif key=='source_terminal':src=Path(prep['source_receipt']['path'])
 elif key=='storage':src=S/'attempt-once/sequence0062.compact.sqlite.storage.json'
 elif key=='sealed':src=S/'attempt-once/sealed-compact-full-byte-readback.json'
 elif key=='independent_storage':src=S/'attempt-once/independent-storage-readback.json'
 else:assert sha(src)==pin['sha256']
 dst=NEW/pin['name'];shutil.copyfile(src,dst);c['metadata'][key]=dict(name=dst.name,bytes=dst.stat().st_size,sha256=sha(dst))
def transform(s):
 pins=[]
 def protect(m):pins.append(m.group());return '__FROZEN_SHA_%d__'%(len(pins)-1)
 s=re.sub(r'\b[0-9a-f]{64}\b',protect,s)
 s=s.replace('0008','0062').replace('rank5','rank7').replace('rank-5/','rank-7/').replace('replay-rank5','replay-rank7')
 for a,b in [(196,182),(10579,7119),(18915,22854),(574,214),(1911611392,1706647552)]:s=re.sub(r'\b'+str(a)+r'\b',str(b),s)
 s=s.replace("batch['rank'] == 5","batch['rank'] == 7").replace("batch['selected_member_count'] == 28","batch['selected_member_count'] == 35")
 for i,v in enumerate(pins):s=s.replace('__FROZEN_SHA_%d__'%i,v)
 s=s.replace("batch['all_original_file_members_to_verify'] == 42", "batch['all_original_file_members_to_verify'] == 35").replace("batch['all_original_directory_members_to_verify'] == 7", "batch['all_original_directory_members_to_verify'] == 6")
 s=s.replace("all_original_file_members_SHA_passed=41", "all_original_file_members_SHA_passed=t['contract']['all_original_file_members_to_verify']-1").replace("all_original_directory_members_checked=6", "all_original_directory_members_checked=t['contract']['all_original_directory_members_to_verify']-1")
 return s
names=['batch_source_admission.py','run_first0008_complete_cache_candidate.py','preflight_first0008_complete_cache_candidate.py','control_first0008_once.py','collect_first0008_once.py','check_source_binding_controls.py','check_once_control_and_collection.py','check_actual_storage_and_model_source.py']
for name in names:
 dst=NEW/name.replace('0008','0062');assert not dst.exists();dst.write_text(transform((OLD/name).read_text()))
q=NEW/'batch_source_admission.py';c['reader_sources'][q.name]=dict(name=q.name,bytes=q.stat().st_size,sha256=sha(q))
runner=NEW/'run_first0062_complete_cache_candidate.py';c['runner']=dict(name=runner.name,bytes=runner.stat().st_size,sha256=sha(runner))
c['resources']['expected_decoded_scratch_bytes']=done['compact_bytes'];c['resources']['scratch_identity_max_bytes']=done['compact_bytes']
c['scope']='Preparation only:original0062 179events,9677factor rows,six frozen independent checks;semantic1e-8/factor1e-4,no staging or numerical execution.'
chain=c['verification_source_chain'];chain.pop('complete0008_source_storage_proof_SHA');chain['complete0062_source_storage_proof_SHA']=sha(S/'attempt-once/independent-storage-readback.json');chain['transport_proofs_scope']='Prior0030Mac and0032Linux controls for unchanged reader;0062 must independently reread all22324 own witnesses and789 typed tables before numeric checks.'
schedule=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json');assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e';sc=json.loads(schedule.read_bytes());selected=[e for e in sc['events'] if e['sequence_id']=='0062'];assert len(selected)==182;c['factor_origin_us']=sc['origin_us_by_sequence']['0062']
plan=next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'));assert sha(plan['path'])==plan['sha256'];actual=json.loads(Path(plan['path']).read_bytes());assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==actual['events_sha256']
cp=NEW/'first0062-complete-cache-candidate-contract.json';dump(cp,c)
files=[]
for row in stage['files']:
 if row['name'].startswith('runtime/'):
  src=NEW/'batch_source_admission.py' if row['name'].endswith('batch_source_admission.py') else Path(row['source']);files.append(dict(source=str(src),name=row['name'],bytes=src.stat().st_size,sha256=sha(src)))
for q in [runner,cp,NEW/'preflight_first0062_complete_cache_candidate.py']+[NEW/v['name'] for v in c['metadata'].values()]:files.append(dict(source=str(q),name=q.name,bytes=q.stat().st_size,sha256=sha(q)))
gz=S/'attempt-once/sequence0062.compact.sqlite.gz';assert sha(gz)==done['stored_SHA'];files.append(dict(source=str(gz),name='sample/sequence-0.compact.sqlite.gz',bytes=done['stored_bytes'],sha256=done['stored_SHA']))
for name in ['plan.json','receipt.json']:
 row=next(x for x in prep['original_files'] if x['archive_member'].endswith('/'+name));assert sha(row['path'])==row['sha256'];files.append(dict(source=row['path'],name='sample/'+name,bytes=row['bytes'],sha256=row['sha256']))
assert len(files)==19 and len({x['name'] for x in files})==19
m=dict(kind='teacher1337_0062_full_numeric_preparation_only_v1',sequence='0062',seed=1337,total_bytes=sum(x['bytes'] for x in files),files=files,expected_decoded_scratch_bytes=done['compact_bytes'],storage_followup=ref(S/'complete-storage-qualified-followup.json'),original_runner=stage['original_runner'],six_oracle_call_AST_unchanged=True,factor_function_AST_unchanged_after_sequence_and_count_substitution=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],cross_host_staging_executed=False,numerical_execution=False,execution_authorized_by_this_record=False,new_GPU_CPU_RAM_thread_affinity_limits=False)
dump(NEW/'candidate-stage-manifest.json',m)
def fn(text,name):return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
def six(text):return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify_sequence']
oldtext=(OLD/old['runner']['name']).read_text();assert six(runner.read_text())==six(oldtext)
assert fn(runner.read_text().replace('0062','0008').replace('7119','10579'),'independent_original_factors')==fn(oldtext,'independent_original_factors')
for name in ['full_inputs','runtime_contract']:assert fn(runner.read_text(),name)==fn(oldtext,name)
for q in NEW.glob('*.py'):compile(q.read_text(),str(q),'exec')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0062',events=182,factor_rows=7119,witnesses=22854,typed_tables=214,decoded_bytes=done['compact_bytes'],stage_bytes=m['total_bytes'],stage_files=19,source_template=ref(OLD/'first0008-complete-cache-candidate-contract.json'),new_manifest=ref(NEW/'candidate-stage-manifest.json'),own_decoded_size_resource_estimate_used=True,source_rank7_archive35selected_members_bound=True,original_math_runtime_inputs_and_tolerances_unchanged=True,actual_numeric_or_stage_or_SSH_calls=0,Task_created=False)
dump(NEW/'source-preparation-only.json',record);print(json.dumps(record))
