"""Prepare, but never stage or execute, original0055 full numerical candidate."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OLD=ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/first0037-complete-numeric-preparation'
STORAGE=HERE.parent/'teacher1337-sequence0055-storage-preparation-20261030'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):
 p=Path(p);return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,o):
 with Path(p).open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')
old_runner=OLD/'run_first0037_complete_cache_candidate.py'
assert sha(old_runner)=='e3a84fe4dd46deddeb1147bf229254a9b2afb717dcf2e8743206d8f35b3b2eab'
old=json.loads((OLD/'first0037-complete-cache-candidate-contract.json').read_text())
prep=json.loads((STORAGE/'preparation.json').read_text())
assert sha(STORAGE/'preparation.json')=='b72c2ad7da201ed78ce6d3f8dbd22edf768643a30e0635b759abda6ef0be60c2'
follow=json.loads((STORAGE/'complete-storage-qualified-followup.json').read_text())
assert follow['sequence']=='0055' and follow['all_schema_witness_key_order_and_original_witness_bytes_verified']
assert json.loads((STORAGE/'attempt-once/actual-exit.json').read_text())['exit_code']==0
contract=copy.deepcopy(old);contract.update(kind='real_teacher_sequence0055_payload_cache_first_numeric_contract_v1',sequence_id='0055',expected_events=199,expected_factor_rows=3123,original_files=prep['original_files'],original_database=prep['database'])
contract['metadata'].pop('source_bytes')
originals={k:OLD/v['name'] for k,v in contract['metadata'].items()}
originals.update(source_preparation=STORAGE/'preparation.json',source_terminal=Path(prep['source_receipt']['path']),storage=STORAGE/'attempt-once/sequence0055.compact.sqlite.storage.json',sealed=STORAGE/'attempt-once/sealed-compact-full-byte-readback.json',independent_storage=STORAGE/'attempt-once/independent-storage-readback.json')
for k,source in originals.items():
 name=k+'.json' if k=='source_preparation' else old['metadata'][k]['name']
 dst=HERE/name;shutil.copyfile(source,dst);contract['metadata'][k]=dict(name=name,bytes=dst.stat().st_size,sha256=sha(dst))
# Preserve the reader itself and all numerical oracles; only source admission is new.
stage=json.loads((OLD/'source-stage-manifest.json').read_text());files=[]
for row in stage['files']:
 if row['name'].startswith('runtime/'):
  source=Path(row['source']);assert sha(source)==row['sha256'] and source.stat().st_size==row['bytes'];files.append(dict(row))
helper=HERE/'batch_source_admission.py';contract['reader_sources'][helper.name]=dict(name=helper.name,bytes=helper.stat().st_size,sha256=sha(helper));files.append(dict(source=str(helper),name='runtime/'+helper.name,bytes=helper.stat().st_size,sha256=sha(helper)))
schedule=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json');assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e'
contract['factor_origin_us']=json.loads(schedule.read_text())['origin_us_by_sequence']['0055']
contract['resources']['expected_decoded_scratch_bytes']=follow['compact_bytes']
contract['scope']='Preparation only: original0055 199events,3123factor rows, original six frozen oracles, semantic1e-8/factor1e-4. No authority inferred for staging or numerical execution.'
chain=contract['verification_source_chain'];chain.pop('complete0037_source_storage_proof_SHA');chain['complete0055_source_storage_proof_SHA']=sha(STORAGE/'attempt-once/independent-storage-readback.json');chain['transport_proofs_scope']='Prior0030Mac and0032Linux exact-byte controls for the unchanged reader;0055 must independently reread all22383 own witnesses and454 typed tables before numerical checks.'
s=old_runner.read_text();s=s.replace('0037','0055').replace('4358','3123').replace('15192','22383').replace('len(report[\'tables\'])==449','len(report[\'tables\'])==454').replace('== 119','== 199').replace('==119','==199').replace('4952903680','7131512832').replace('1168982016','1800871936')
s=s.replace("source = docs['source_bytes']","source = docs['source_preparation']")
a=s.index("        assert source['source_task']==source_terminal['source_task']")
b=s.index("        assert storage_proof['all_original_witness_bytes_independently_equal']",a)
s=s[:a]+"        from batch_source_admission import admit_batch_source\n        source_files = admit_batch_source(source, source_terminal, contract)\n"+s[b:]
s=s.replace('Run inside the qualified, network-disabled CPU container','Run inside the qualified container without adding GPU or CPU restrictions')
compile(s,'candidate0055','exec');runner=HERE/'run_first0055_complete_cache_candidate.py';runner.write_text(s)
contract['runner']=dict(name=runner.name,bytes=runner.stat().st_size,sha256=sha(runner))
# Same six-oracle call and original factor helper execution; sequence constants are explicit.
def calls(text,name):
 return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr==name]
assert calls(s,'verify_sequence')==calls(old_runner.read_text(),'verify_sequence')
contract_path=HERE/'first0055-complete-cache-candidate-contract.json';dump(contract_path,contract)
for p in [runner,contract_path]+[HERE/v['name'] for v in contract['metadata'].values()]:files.append(dict(source=str(p),name=p.name,bytes=p.stat().st_size,sha256=sha(p)))
files += [dict(source=str(STORAGE/'attempt-once/sequence0055.compact.sqlite.gz'),name='sample/sequence-0.compact.sqlite.gz',bytes=follow['stored_bytes'],sha256=follow['stored_SHA'])]
for name in ['plan.json','receipt.json']:
 row=next(r for r in prep['original_files'] if Path(r['path']).name==name);assert sha(row['path'])==row['sha256'];files.append(dict(source=row['path'],name='sample/'+name,bytes=row['bytes'],sha256=row['sha256']))
assert len({r['name'] for r in files})==len(files)
dump(HERE/'candidate-stage-manifest.json',dict(kind='teacher1337_0055_full_numeric_candidate_preparation_only_v1',files=files,storage_followup=ref(STORAGE/'complete-storage-qualified-followup.json'),original_runner=ref(old_runner),six_oracle_call_AST_unchanged=True,full_semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],cross_host_staging_executed=False,numerical_execution=False,execution_authorized_by_this_record=False,new_GPU_CPU_RAM_thread_affinity_limits=False))
print(json.dumps(dict(candidate=str(contract_path),files=len(files),stage_bytes=sum(r['bytes'] for r in files),factor_origin_us=contract['factor_origin_us'],numeric_execution=False)))
