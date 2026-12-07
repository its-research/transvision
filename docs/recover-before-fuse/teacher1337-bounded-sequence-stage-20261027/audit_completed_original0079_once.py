"""Recheck completed0079 output and whole-archive-derived member provenance only."""
from pathlib import Path
import ast,datetime,hashlib,json,os,time
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';T=D/'teacher1337-bounded-sequence-stage-20261027';O=B/'teacher1337-sequence0079-original-numeric-terminal-readback-20261028T0252'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def main():
 audit=T/'teacher1337-original0079-postconditions-source-full-readback-20261028.json';assert not audit.exists()
 pins=json.loads((O/'complete-output-file-SHA-readback.json').read_bytes())
 for name,pin in pins.items():assert (O/name).stat().st_size==pin['bytes'] and sha(O/name)==pin['sha256'],name
 r=json.loads((O/'output/verification/sequence-numeric-result.json').read_bytes());n=r['numeric'];c=json.loads((O/'sequence0079-original-numeric-contract.json').read_bytes());storage=json.loads((O/'output/verification/independent-storage.json').read_bytes());end=json.loads((O/'output/verification/terminal.json').read_bytes());source=json.loads((O/'sequence0079-current-original-source-binding.json').read_bytes())
 for pin in c['metadata'].values():assert (O/pin['name']).stat().st_size==pin['bytes'] and sha(O/pin['name'])==pin['sha256']
 index=B/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json';assert sha(index)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9';ix=json.loads(index.read_bytes());ip=next(row for row in ix['source_pins'] if row['sha256']==source['inventory_sha256']);inventory=Path(ip['path']);assert sha(inventory)==source['inventory_sha256'];iv=json.loads(inventory.read_bytes());expected={x['name']:x for x in iv['files'] if x['name'].startswith('rank-6/0079/')};assert len(expected)==len(source['members'])==7
 registered=next(x for x in ix['registered_archives'] if x['rank']==6)
 assert source['rank']==6 and source['sequence']=='0079' and source['original_archive_sha256']==c['archive_sha256']==registered['registered_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
 stage=Path(source['staging_receipt_path']);assert sha(stage)==source['staging_receipt_sha256'];staged=json.loads(stage.read_bytes());assert staged['ready'] and staged['all_inventory_file_members_streamed']==len(iv['files'])==35
 assert staged['complete_archive_sha256']==c['archive_sha256'] and staged['complete_archive_bytes']==c['archive_bytes']==registered['registered_bytes']==34284235654
 assert sha(T/'stage_verified_sequence.py')==source['stager_sha256']=='6bd6838fa82d481601c88d5e6a3ee463a2ec774e4ea660184139af910dac031f'
 assert sha(T/'bind_staged_sequence_for_consumer.py')==source['consumer_binding_entry_sha256']=='98a99afdb5588a2906ee754227c95b66bf664b972abc2d4b22b444abb48814b0'
 derived={x['archive_member']:x for x in staged['staged_members']};assert set(derived)==set(expected)
 archive=B/'teacher1337-original-rank-transport-20261027/rank6/replay-rank6.tar.gz';before=archive.stat();assert before.st_size==c['archive_bytes']
 print(json.dumps({'phase':'readonly_whole_original_rank6_SHA_reread','bytes':before.st_size,'numeric_execution':False}),flush=True)
 assert sha(archive)==c['archive_sha256'];after=archive.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
 for row in source['members']:
  f=Path(row['path']);pin=expected[row['archive_member']];derived_pin=derived[row['archive_member']]
  assert not derived_pin['historical_member_sha_present']
  assert f.stat().st_size==row['bytes']==pin['bytes']==derived_pin['bytes'] and sha(f)==row['sha256']==derived_pin['sha256'],str(f)
 assert r['original_database_sha256']==derived['rank-6/0079/sequence-0.sqlite']['sha256'] and n['database_sha256']==r['compact_database_sha256']!=r['original_database_sha256']
 assert storage['all_raw_witness_SHA_pass'] and storage['witnesses']==15751 and storage['typed_tables']==469
 original=B/'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py';assert sha(original)=='7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
 f=next(x for x in ast.walk(ast.parse(original.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='verify_sequence');nodes=[x for x in f.body if isinstance(x,(ast.Assert,ast.For))][1:];assert len(nodes)==3 and not any(isinstance(x,ast.Call) for y in nodes for x in ast.walk(y));env={'structure':n['structure'],'causal':n['causal'],'fresh':n['fresh_state'],'action':n['action'],'targets':n['targets'],'features':n['runtime_raw_cache203_context']};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(original),'exec'),env)
 assert n['targets']['events']==99 and end['status']=='completed' and end['sequence_numeric_passed'] and end['verified_scratch_released']
 assert end['numeric_result_sha256']==sha(O/'output/verification/sequence-numeric-result.json') and end['independent_storage_sha256']==sha(O/'output/verification/independent-storage.json')
 record={'at':datetime.datetime.now().astimezone().isoformat(),'seed':1337,'sequence':'0079','events':99,'observations':n['causal']['observations'],'teacher_model_improvement_labels':n['targets']['labels'],'fresh_states':n['fresh_state']['states'],'predictions':n['fresh_state']['predictions'],'max_fresh_abs':n['fresh_state']['max_abs_error'],'max_target_abs':n['targets']['max_abs_error'],'elapsed_seconds_independent_check_not_formal_I':r['elapsed_seconds'],'all_collected_files_SHA_reread':True,'all_original_seven_source_members_SHA_reread':True,'historical_inventory_has_member_SHA':False,'member_SHA_current_derived_under_verified_whole_original_archive':True,'whole_original_archive_current_SHA_reread':True,'original_archive_sha256':c['archive_sha256'],'physical_compact_SHA_not_original_SQLite_SHA':True,'original_database_sha256':r['original_database_sha256'],'compact_database_sha256':r['compact_database_sha256'],'independent_storage_witnesses':15751,'independent_storage_typed_tables':469,'original_six_numeric_oracles_completed':True,'original_frozen_postconditions_rechecked':True,'postcondition_source_SHA':sha(original),'postcondition_AST_SHA':hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest(),'result_report':str(O/'output/verification/sequence-numeric-result.json'),'result_SHA':sha(O/'output/verification/sequence-numeric-result.json'),'actual_supervisor_container_exit_code':0,'collector_actual_observed_exit_code':0,'ATOL_RTOL':[1e-8,1e-8],'model_improvement_targets_not_physical_identity_risk':True,'factor_and_source_aware_full46_join_still_required':True,'full46_accepted':False,'full_A_K_complete':False,'teacher3407_modified':False,'source_deleted':False}
 with audit.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
 ledger=D/'full-A-K-post-optimized-audit-reconciliation-20261021.json';x=json.loads(ledger.read_bytes());x['teacher1337_original0079_first_complete_six_oracle_20261028']={'audit':str(audit),'audit_SHA':sha(audit),**record};x['current_progress_updated_at']=record['at'];x['next_action']=x['next_action'].replace('four teacher1337 original numeric attempts0079/0032/0047/0060','three teacher1337 original numeric attempts0032/0047/0060').replace('reuse passed original0078/0087','reuse passed original0078/0079/0087');tmp=ledger.with_suffix('.0079pass.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,ledger);print(json.dumps(record),flush=True)
if __name__=='__main__':main()
