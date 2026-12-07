from pathlib import Path
import json,hashlib,ast,datetime,copy
B=Path('/Volumes/Data/test/recover-before-fuse');T=B/'local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027';C=T/'independent-reader-payload-cache-candidate-20261028';old=C/'first0030-complete-numeric-preparation';new=C/'first0037-complete-numeric-preparation';new.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
proof=json.loads((T/'original0037-source-and-lossless-storage-independent-final-readback-20261028.json').read_bytes())
assert proof['actual_whole_source_tool_exit_code']==proof['actual_whole_storage_tool_exit_code']==0
source_root=B/'teacher1337-rank3-sequence0037-direct-source-readback-20261028T0640';store=B/'teacher1337-original0037-source-bound-lossless-storage-20261028T0650'
src=json.loads((old/'source_bytes.json').read_bytes());src.update(at=datetime.datetime.now().astimezone().isoformat(),sequence='0037',actual_whole_source_tool_session=56071,complete_registered_archive_bytes=proof['registered_full_archive_bytes'],complete_registered_archive_SHA=proof['registered_full_archive_SHA'],root_independently_reread_all7_selected_bytes=proof['all_selected7_bytes_independently_reread'],source_receipt=proof['source_receipt'],source_receipt_SHA=proof['source_receipt_SHA'],files=proof['selected_source_files'])
assert sum(r['bytes'] for r in src['files'])==5782736934
for r in src['files']:
 p=Path(r['path']);assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
write(new/'source_bytes.json',src)
metadata={'sources':old/'sources.json','constructor':old/'constructor.json','source_bytes':new/'source_bytes.json','source_terminal':Path(proof['source_receipt']),'storage':store/'sequence0037.compact.sqlite.storage.json','sealed':store/'sealed-compact-full-byte-readback.json','independent_storage':store/'independent-storage-readback.json','Linux_transport':old/'Linux_transport.json','Mac_transport':old/'Mac_transport.json'}
contract=json.loads((old/'first0030-complete-cache-candidate-contract.json').read_bytes());contract.update(kind='real_teacher_sequence0037_payload_cache_first_numeric_contract_v1',sequence_id='0037',artifact='replay-rank3',archive_sha256=proof['registered_full_archive_SHA'],archive_bytes=proof['registered_full_archive_bytes'],expected_events=119)
contract['scope']='First complete original0037 teacher qualification:119events,4358original factor rows; original six frozen oracles and original semantic1e-8/factor1e-4; preparation only, separate staging/numerical authority required; no repeats or current task changes.'
contract['resources']['expected_decoded_scratch_bytes']=1168982016
schedule=B/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json';assert sha(schedule)=='e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e';events=json.loads(schedule.read_bytes());contract['factor_origin_us']=events['origin_us_by_sequence']['0037']
plan=json.loads((source_root/'original0037/plan.json').read_bytes());sequence_events=[e for e in events['events'] if e['sequence_id']=='0037'];assert len(sequence_events)==119
assert hashlib.sha256(json.dumps(sequence_events,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==plan['events_sha256']
contract['metadata']={}
for key,path in metadata.items():
 spec0=json.loads((old/'first0030-complete-cache-candidate-contract.json').read_bytes())['metadata'][key]
 name=spec0['name'];dest=new/name
 if dest!=path:dest.write_bytes(path.read_bytes())
 contract['metadata'][key]={'name':name,'bytes':dest.stat().st_size,'sha256':sha(dest)}
assert contract['metadata']['source_terminal']['sha256']==proof['source_receipt_SHA']
assert contract['metadata']['storage']['sha256']==proof['storage_receipt_SHA']
assert contract['metadata']['independent_storage']['sha256']==proof['independent_storage_proof_SHA']
contract['verification_source_chain']['complete0037_source_storage_proof_SHA']=sha(T/'original0037-source-and-lossless-storage-independent-final-readback-20261028.json')
contract['verification_source_chain']['transport_proofs_scope']='Prior0030Mac full witness and0032Linux full witness exact-byte controls for same reader;0037must independently reread all15192 own witnesses before numerical checks.'
entry=(old/'run_first0030_complete_cache_candidate.py').read_text().replace('0030','0037').replace('3299','4358').replace('148','119').replace('7070559331','5782736934').replace('rank-5/','rank-3/').replace('==21239','==15192').replace('== 21239','== 15192').replace('==424','==449').replace('6190182400','4952903680').replace('1246150656','1168982016')
# Keep the explicit0030-specific name in the pre-existing Mac transport proof.
assert "docs['Mac_transport']['all21239_witness_payloads_exact_bytes_equal']" in entry
f=new/'run_first0037_complete_cache_candidate.py';compile(entry,str(f),'exec');f.write_text(entry);contract['runner']={'name':f.name,'bytes':f.stat().st_size,'sha256':sha(f)}
cf=new/'first0037-complete-cache-candidate-contract.json';write(cf,contract)
pre=(old/'preflight_first0030_complete_cache_candidate.py').read_text().replace('0030','0037').replace('3299','4358').replace('148','119');fpre=new/'preflight_first0037_complete_cache_candidate.py';compile(pre,str(fpre),'exec');fpre.write_text(pre)
control=(old/'control_first0030_once.py').read_text().replace('0030','0037').replace('148','119').replace('1246150656','1168982016')
control=control.replace("assert set(active)<={'rbf-teacher1337-seq0060-original-numeric-20261028'}", "assert set(active)<={'rbf-teacher1337-seq0060-original-numeric-20261028','rbf-original1337-first0030-cache-numeric-20261028-numeric'}")
fcontrol=new/'control_first0037_once.py';compile(control,str(fcontrol),'exec');fcontrol.write_text(control)
collect=(old/'collect_first0030_once.py').read_text().replace('0030','0037').replace('3299','4358').replace('148','119').replace('21239','15192').replace('424','449').replace('replay-rank5','replay-rank3').replace('d5d49792c01326e54bb2b5306e6bc7574a82f86e12ab239ff09394a6ea946617',proof['original_SQLite_SHA']).replace('67a398d76e5838690269cc5515badf759228925ccec6cc26f425c25dd6a67ccf',proof['compact_SQLite_SHA'])
fcollect=new/'collect_first0037_once.py';compile(collect,str(fcollect),'exec');fcollect.write_text(collect)
manifest=json.loads((old/'source-stage-manifest.json').read_bytes());files=[]
for spec in manifest['files']:
 v=copy.deepcopy(spec)
 if v['name']=='sample/sequence-0.compact.sqlite.gz':path=store/'sequence0037.compact.sqlite.gz'
 elif v['name'].startswith('sample/'):path=source_root/'original0037'/Path(v['name']).name
 elif v['name'].startswith('runtime/'):path=Path(v['source'])
 else:path=new/Path(v['name'].replace('0030','0037'))
 v.update(source=str(path),name=v['name'].replace('0030','0037'),bytes=path.stat().st_size,sha256=sha(path));files.append(v)
manifest.update(kind='first0037_complete_independent_numeric_stage_v1',sequence='0037',files=files,total_bytes=sum(v['bytes'] for v in files),scope='Prepared119event/4358factor first full numerical audit; source-transfer-only authority does not authorize this stage or numeric attempt; no tasks started.')
write(new/'source-stage-manifest.json',manifest)
def funcs(src):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
a=funcs((old/'run_first0030_complete_cache_candidate.py').read_text());b=funcs(entry)
common=['sha','ordinary','pinned_json','full_inputs','runtime_contract'];assert all(a[k]==b[k] for k in common)
def oracle_block(src):
 t=ast.parse(src)
 return next(ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Name) and i.context_expr.func.id=='bind_compact_sqlite' for i in n.items))
assert oracle_block(entry)==oracle_block((old/'run_first0030_complete_cache_candidate.py').read_text())
assert contract['factor_source_SHA']== '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'
assert contract['factor_function_source_SHA']=='349423d30e6cff74efc13e0e3b1838e544d9f677193b176b0e437f126774c740'
summary={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0037','events':119,'original_factor_rows':4358,'stage_files':len(files),'stage_bytes':manifest['total_bytes'],'manifest_SHA':sha(new/'source-stage-manifest.json'),'entry_SHA':sha(f),'contract_SHA':sha(cf),'controller_SHA':sha(fcontrol),'collector_SHA':sha(fcollect),'original7_source_files_full_SHA_reread':True,'original7_bytes':5782736934,'frozen_full_six_oracle_call_block_AST_equal':True,'unchanged_helpers_AST':common,'frozen_factor_function_source_SHA':contract['factor_function_source_SHA'],'original_semantic_ATOL_RTOL':[1e-8,1e-8],'original_factor_ATOL_RTOL':[1e-4,1e-4],'large_data_not_copied_on_Mac':True,'source_paths_only_in_manifest':True,'remote_staging_started':False,'numeric_started':False,'existing_tasks_modified':False,'specific_new_stage_and_first_numeric_authorization_pending':True}
write(new/'preparation-source-and-original-oracle-controls.json',summary);print(json.dumps(summary))
