from pathlib import Path
import ast,json,hashlib,shutil,datetime
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse')
C=D/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate'
F=D/'teacher-a100-numeric-migration-20261026/incremental-collector-source-preflight-v2-20261027/driver'
O=C/'explicit-verification-chain-v1';assert not O.exists();O.mkdir()
def sha(b):return hashlib.sha256(b).hexdigest()
original_manifest=(F/'input-manifest.json').read_bytes();M=sha(original_manifest);assert M=='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'
ORIG='09fe0ce2964b578cc502161ad6e06ed1a12a1295e69ebd9c6e953cec4bf7c362';ENT='65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75';OLD='5926f1bcd4a2b493040cf0cbc2054be15a77efce560c7f10e67360f4c09616b7';NEW='42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'
for name in ['validate_mixed_teacher_receipt.py','validate_mixed_native_provenance.py','prepare_mixed_numeric_manifest.py']:(O/name).write_bytes((F/name).read_bytes())
(O/'original-input-manifest.json').write_bytes(original_manifest)
entry=(C/'verify_portable_sequence_targets_payload_cache_candidate.py').read_bytes();reader=(C/'compact_teacher_live_reader_payload_cache_candidate.py').read_bytes();assert sha(entry)==ENT and sha(reader)==NEW
(O/'verification-entry.py').write_bytes(entry);(O/'verification-reader.py').write_bytes(reader)
s=(F/'run_mixed_teacher_numeric.py').read_text();assert sha(s.encode())=='5da60000d13649f432149fe664bd043c1a1b595dbf0d5ccc81fc59891e81c631'
s=s.replace("ENTRY_SHA='"+ORIG+"'", "ORIGINAL_ENTRY_SHA='"+ORIG+"'\nENTRY_SHA='"+ENT+"'\nORIGINAL_MANIFEST_SHA='"+M+"'\nREADER_SHA='"+NEW+"'",1)
needle=" assert data['kind']=='complete_mixed_teacher_numeric_inputs_v2'"
extra=""" assert sha(P/'original-input-manifest.json')==ORIGINAL_MANIFEST_SHA
 original=json.loads((P/'original-input-manifest.json').read_bytes())
 assert {k:v for k,v in data.items() if k not in ('verification_source_chain','driver_pins')}=={k:v for k,v in original.items() if k!='driver_pins'}
 chain=data['verification_source_chain'];assert chain['kind']=='explicit_payload_cache_verification_overlay_v1'
 assert chain['original_manifest_sha256']==ORIGINAL_MANIFEST_SHA
 assert chain['original_entry_sha256']==ORIGINAL_ENTRY_SHA and chain['candidate_entry_sha256']==ENTRY_SHA
 assert chain['original_reader_sha256']=='OLD_READER' and chain['candidate_reader_sha256']==READER_SHA
 assert set(chain['source_files'])=={'verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py'}
 for name,pin in chain['source_files'].items():assert sha(P/name)==pin
 effective=dict(original['source_bindings']['frozen_runtime_files'])
 effective['runtime/verify_portable_sequence_targets_candidate.py']=ENTRY_SHA
 effective['runtime/independent-storage-v2/compact_teacher_live_reader.py']=READER_SHA
 assert chain['effective_runtime_files']==effective
 assert chain['source_files']['verification-entry.py']==ENTRY_SHA and chain['source_files']['verification-reader.py']==READER_SHA
 assert {k:v for k,v in data['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in original['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
""".replace('OLD_READER',OLD)
assert s.count(needle)==1;s=s.replace(needle,extra+needle,1)
needle=" assert seen==set(expected) and sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA"
replacement=""" assert seen==set(expected) and sha(root/'verify_portable_sequence_targets_candidate.py')==ORIGINAL_ENTRY_SHA
 # The original archive has been verified in full before the explicit verifier-only overlay.
 assert sha(root/'independent-storage-v2/compact_teacher_live_reader.py')=='OLD_READER'
 assert sha(P/'verification-entry.py')==ENTRY_SHA and sha(P/'verification-reader.py')==READER_SHA
 (root/'verify_portable_sequence_targets_candidate.py').write_bytes((P/'verification-entry.py').read_bytes())
 (root/'independent-storage-v2/compact_teacher_live_reader.py').write_bytes((P/'verification-reader.py').read_bytes())
 assert sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA and sha(root/'independent-storage-v2/compact_teacher_live_reader.py')==READER_SHA""".replace('OLD_READER',OLD)
assert s.count(needle)==1;s=s.replace(needle,replacement)
needle='original_frozen_entry_sha256=ENTRY_SHA';assert s.count(needle)==1;s=s.replace(needle,'original_frozen_entry_sha256=ORIGINAL_ENTRY_SHA,verification_entry_sha256=ENTRY_SHA,verification_reader_sha256=READER_SHA,original_input_manifest_sha256=ORIGINAL_MANIFEST_SHA')
(O/'run_mixed_teacher_numeric.py').write_text(s)
j=(F/'join_mixed_teacher_numeric.py').read_text();assert sha(j.encode())=='cd90e4f7b374ef7f1c680bda1974304c32b242421f4e5798c2dc97fea1bb6b3e'
j=j.replace('read_manifest,sha,OLD,NEW,ENTRY_SHA','read_manifest,sha,OLD,NEW,ENTRY_SHA,ORIGINAL_ENTRY_SHA,ORIGINAL_MANIFEST_SHA,READER_SHA',1)
assert j.count(OLD)==1;j=j.replace(OLD,NEW)
needle="data['source_bindings']['frozen_runtime_files']['runtime/independent-storage-v2/'+name]";assert j.count(needle)==1;j=j.replace(needle,"data['verification_source_chain']['effective_runtime_files']['runtime/independent-storage-v2/'+name]")
needle="assert r['original_frozen_entry_sha256']==ENTRY_SHA and r['oracle_sources']==PINS";assert j.count(needle)==1
j=j.replace(needle,"assert r['original_frozen_entry_sha256']==ORIGINAL_ENTRY_SHA and r['oracle_sources']==PINS\n  assert r['verification_entry_sha256']==ENTRY_SHA and r['verification_reader_sha256']==READER_SHA and r['original_input_manifest_sha256']==ORIGINAL_MANIFEST_SHA")
needle="'oracle_sources':PINS,'full_teacher_scientific_acceptance'";assert j.count(needle)==1
j=j.replace(needle,"'oracle_sources':PINS,'original_input_manifest_sha256':ORIGINAL_MANIFEST_SHA,'verification_entry_sha256':ENTRY_SHA,'verification_reader_sha256':READER_SHA,'full_teacher_scientific_acceptance'")
(O/'join_mixed_teacher_numeric.py').write_text(j)
m=json.loads(original_manifest);m['driver_pins']['run_mixed_teacher_numeric.py']=sha(s.encode())
effective=dict(m['source_bindings']['frozen_runtime_files']);effective['runtime/verify_portable_sequence_targets_candidate.py']=ENT;effective['runtime/independent-storage-v2/compact_teacher_live_reader.py']=NEW
m['verification_source_chain']={'kind':'explicit_payload_cache_verification_overlay_v1','original_manifest_sha256':M,'original_entry_sha256':ORIG,'candidate_entry_sha256':ENT,'original_reader_sha256':OLD,'candidate_reader_sha256':NEW,'effective_runtime_files':effective,'source_files':{n:sha((O/n).read_bytes()) for n in ['verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py']}}
(O/'candidate-input-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
for p in O.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
def funcs(src):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)}
a=funcs((F/'run_mixed_teacher_numeric.py').read_text());b=funcs(s)
assert {k for k in a if a[k]!=b[k]}=={'read_manifest','stage_frozen_runtime','main'}
# Loading and numerical call orchestration remain exact except explicit report provenance fields.
bm=ast.parse(s);am=ast.parse((F/'run_mixed_teacher_numeric.py').read_text())
def calls(tree):return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['verify_native_sequence','verify_targets','verify_sequence','verify_reference_files','materialize_sequence']]
assert calls(am)==calls(bm)
report={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'candidate_driver_manifest_join_preparation_not_deployed','files':{p.name:sha(p.read_bytes()) for p in O.iterdir() if p.is_file()},'original_producer_and_input_fields_equal':all(m[k]==json.loads(original_manifest)[k] for k in ['rows','events','receipt','published_plan','source_bindings','source_expectation_sha256_by_producer']),'numerical_call_AST_equal':True,'original_archive_SHA_and_all_member_checks_retained':True,'actual_candidate_verifier_source_identity_recorded':True,'original_entry_identity_separately_recorded':True,'syntax_passed':True,'runtime_qualification_passed':False,'candidate_join_positive_and_tamper_checks_passed':False,'prefix_numeric_control_passed':False,'deployment_ready':False,'teacher_modified':False,'numerical_execution':False}
(O/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'directory':str(O),'syntax_passed':True,'numerical_call_AST_equal':True,'deployment_ready':False}))
