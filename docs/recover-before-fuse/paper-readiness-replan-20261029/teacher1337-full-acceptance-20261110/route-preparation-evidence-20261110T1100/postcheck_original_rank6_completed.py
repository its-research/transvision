"""Postcheck completed original rank6 cases; never rerun numeric oracles."""
from pathlib import Path
import argparse,ast,datetime,hashlib,json,sys
B=Path('/Volumes/Data/test/recover-before-fuse');P=Path(__file__).resolve().parent
SPECS={'0079':('43386b0e6e41d0e801aaf85f4bb3682ebd639b50cb1d10097a06478270676189',99,15751,469),'0032':('590ab0fe79c70ae2725981a68b8234133fb82eea43c4fd2917664fd9806f8792',138,21861,559),'0047':('1474f53472c36553afe61009089a97d4bf459319c22480aadc27e5e62c58b050',139,16331,394),'0060':('15e90333ef809a5278beeed7c675b3519428986bf02b88630d2f1c49c42a0000',203,18330,664)}
# 0047's frozen contract is checked again against the actual source file at preparation.
COMMON={'final_model_sha256':'17d56a5bf106c950a924d546cecc71fc882c8d0153d683ba0df6a8d8adbe3d6e','checkpoint_sha256':'ac5d41d918ff20d4779e3bbcdac37b203bcbfa9c779c53b8b67f222f98fe8dc4','cache_manifest_sha256':'4882abe1c88c48559ba188afad45ef2d3be630dd5e79f90e265ea0bc6be39f7a','schedule_sha256':'e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e'}
SEAL_SHA='738e87142dfd4cefd1702835476fd555f34c72950a82b34800a64383f31305b9'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def original_postconditions(n):
 path=B/'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py';assert sha(path)=='7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
 fn=next(x for x in ast.walk(ast.parse(path.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='verify_sequence');body=[x for x in fn.body if isinstance(x,(ast.Assert,ast.For))][1:];assert len(body)==3 and not any(isinstance(x,ast.Call) for z in body for x in ast.walk(z));env={'structure':n['structure'],'causal':n['causal'],'fresh':n['fresh_state'],'action':n['action'],'targets':n['targets'],'features':n['runtime_raw_cache203_context']};exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),env)
 return {'source_SHA':sha(path),'AST_SHA':hashlib.sha256(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False).encode()).hexdigest()}
def numeric_fields(sid,r,storage):
 assert r['sequence_id']==sid and r['seed']==1337 and r['task_id']=='da292c8e4a084b689f8b1daedbc42cbd' and r['unchanged_six_oracles_complete'] is True
 n=r['numeric'];expected=SPECS[sid][1];assert n['targets']['events']==expected
 assert n['database_sha256']==r['compact_database_sha256']==storage['output_sha256'] and r['original_database_sha256']==storage['source_sha256'] and r['original_database_sha256']!=r['compact_database_sha256']
 context=n['runtime_raw_cache203_context'];assert context['complete_original_sequence'] and context['sequence_id']==sid and context['seed']==1337
 for k,v in COMMON.items():assert context[k]==v
 assert n['action']['capacity_undecided_counted_as_optimal'] is False
 for k in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']:assert n[k]['atol']==n[k]['rtol']==1e-8
 return original_postconditions(n)
def metadata(sid,collected):
 assert not sys.flags.optimize;spec=SPECS[sid];contract_file=collected/f'sequence{sid}-original-numeric-contract.json';assert sha(contract_file)==spec[0];c=json.loads(contract_file.read_bytes());assert c['sequence_id']==sid and c['seed']==1337 and c['expected_events']==spec[1] and c['input_manifest_sha256']=='5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de'
 pins=json.loads((collected/'complete-output-file-SHA-readback.json').read_bytes())
 for name,pin in pins.items():assert (collected/name).stat().st_size==pin['bytes'] and sha(collected/name)==pin['sha256']
 docs={}
 for key,pin in c['metadata'].items():
  f=collected/pin['name'];assert f.stat().st_size==pin['bytes'] and sha(f)==pin['sha256'];docs[key]=json.loads(f.read_bytes())
 assert c['metadata']['sources']['sha256']=='b0f8a69a11f9a677f55470af50834f59dc3d0f8f632aa488893cd6d864e19a47'
 assert c['metadata']['constructor']['sha256']=='85d9b2fcb8e02fc841dea9984d90fe23b9e2914a168eb25df383f08d88825b1f'
 assert sha(collected/c['runner']['name'])==c['runner']['sha256']
 supervisor=json.loads((collected/'numeric-supervisor-terminal.json').read_bytes());assert supervisor['observed_container_exit_code']==0
 v=collected/'output/verification';end=json.loads((v/'terminal.json').read_bytes());r=json.loads((v/'sequence-numeric-result.json').read_bytes());s=json.loads((v/'independent-storage.json').read_bytes());assert end['status']=='completed' and end['sequence_numeric_passed'] and end['verified_scratch_released'] and end['contract_sha256']==spec[0]
 assert end['numeric_result_sha256']==sha(v/'sequence-numeric-result.json') and end['independent_storage_sha256']==sha(v/'independent-storage.json')
 assert s['all_raw_witness_SHA_pass'] and s['witnesses']==spec[2] and s['typed_tables']==spec[3]
 post=numeric_fields(sid,r,docs['storage']);return c,docs,r,post

def source_headers(sid,c,docs,full):
 seal_path=P/'rank6-original-whole-archive-verified-identity-seal-20261028.json';assert sha(seal_path)==SEAL_SHA;seal=json.loads(seal_path.read_bytes());audit=Path(seal['full_SHA_actual_audit']);assert sha(audit)==seal['full_SHA_actual_audit_sha256'] and json.loads(audit.read_bytes())['whole_original_archive_current_SHA_reread'] is True
 archive=Path(seal['archive_path']);s=archive.stat();identity={'dev':s.st_dev,'inode':s.st_ino,'size':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns};assert identity==seal['identity']
 assert seal['sha256']==c['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb' and s.st_size==c['archive_bytes']==34284235654
 source=docs['current_source_binding'];assert source['rank']==6 and source['sequence']==sid and source['original_archive_sha256']==c['archive_sha256']
 stage=Path(source['staging_receipt_path']);assert sha(stage)==source['staging_receipt_sha256'];st=json.loads(stage.read_bytes());assert st['ready'] and st['all_inventory_file_members_streamed']==35 and st['complete_archive_sha256']==c['archive_sha256']
 assert sha(P/'stage_verified_sequence.py')==source['stager_sha256']=='6bd6838fa82d481601c88d5e6a3ee463a2ec774e4ea660184139af910dac031f'
 assert sha(P/'bind_staged_sequence_for_consumer.py')==source['consumer_binding_entry_sha256']=='98a99afdb5588a2906ee754227c95b66bf664b972abc2d4b22b444abb48814b0'
 inventory=P.parent/'teacher-compact-storage-20261014/rank6-original-member-inventory.json';assert sha(inventory)==source['inventory_sha256']=='19be205293913ed3b7a84212f33cf9807d1fa4a669dac3f328806247b640d4c4';inv=json.loads(inventory.read_bytes());expected={r['name']:r for r in inv['files'] if r['name'].startswith('rank-6/'+sid+'/')};derived={r['archive_member']:r for r in st['staged_members']};assert set(expected)==set(derived) and len(expected)==len(source['members'])==7
 for row in source['members']:
  f=Path(row['path']);key=row['archive_member'];assert f.is_relative_to(B) and not any(p.is_symlink() for p in (f,*f.parents));assert f.stat().st_size==row['bytes']==expected[key]['bytes']==derived[key]['bytes'];assert row['sha256']==derived[key]['sha256']
  if full:assert sha(f)==row['sha256'],str(f)
 db=derived['rank-6/'+sid+'/sequence-0.sqlite'];assert db['sha256']==docs['storage']['source_sha256']
 return {'shared_archive_identity_seal':str(seal_path),'shared_archive_identity_seal_SHA':SEAL_SHA,'whole_archive_previously_SHA_verified_and_identity_unchanged':True,'historical_inventory_has_member_SHA':False,'all_original_seven_member_SHA_reread':full,'source_schema_and_sealed_current_derived_member_SHA_verified':True}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sequence',choices=sorted(SPECS),required=True);ap.add_argument('--collected',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--metadata-preflight-only',action='store_true');a=ap.parse_args();assert a.collected.is_relative_to(B) and a.output.is_relative_to(B) and not a.output.exists()
 c,docs,r,post=metadata(a.sequence,a.collected);source=source_headers(a.sequence,c,docs,not a.metadata_preflight_only);n=r['numeric'];result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':a.sequence,'seed':1337,'events':SPECS[a.sequence][1],'observations':n['causal']['observations'],'teacher_model_improvement_labels':n['targets']['labels'],'fresh_states':n['fresh_state']['states'],'predictions':n['fresh_state']['predictions'],'postconditions':post,'source_proof':source,'all_collected_file_SHA_passed':True,'metadata_preflight_only':a.metadata_preflight_only,'complete_scoped_six_oracle_source_postcheck_passed':not a.metadata_preflight_only,'original_database_SHA':r['original_database_sha256'],'physical_compact_database_SHA':r['compact_database_sha256'],'physical_compact_not_original_raw_bytes':True,'ATOL_RTOL':[1e-8,1e-8],'actual_container_exit_code':0,'result_file':str(a.collected/'output/verification/sequence-numeric-result.json'),'result_file_SHA':sha(a.collected/'output/verification/sequence-numeric-result.json'),'model_improvement_not_identity_risk':True,'factor_and_original_full46_join_still_required':True,'full46_accepted':False,'priority_training_admitted':False,'full_A_K_complete':False,'numeric_oracles_reexecuted':False,'source_deleted':False}
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
