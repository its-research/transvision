"""Explicit source overlay in a new runtime work copy; never grant replay authority."""
from pathlib import Path
import ast,copy,hashlib,json
RELATIVE='transvision/models/event_track_v2x/persistent_forest.py'
ORIGINAL='7a202dcffc1f973385a0351985d613c5bf71c0dc66e675621d0f37f7d3125ceb'
CANDIDATE='37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def assert_only_predict_changed(old,new):
 oldtree=ast.parse(old);newtree=ast.parse(new);changed=[]
 for n in ast.walk(oldtree):
  if isinstance(n,(ast.ClassDef,ast.Module)):
   for i,child in enumerate(n.body):
    if isinstance(child,ast.FunctionDef) and child.name=='_predict':
     candidates=[x for x in ast.walk(newtree) if isinstance(x,ast.FunctionDef) and x.name=='_predict'];assert len(candidates)==1
     assert ast.dump(child,include_attributes=False)!=ast.dump(candidates[0],include_attributes=False)
     n.body[i]=copy.deepcopy(candidates[0]);changed.append('_predict')
 assert changed==['_predict'] and ast.dump(oldtree,include_attributes=False)==ast.dump(newtree,include_attributes=False)
 # Every propagation, CI, state replay and charge function remains in the unchanged AST.
 return {'changed_functions':changed,'all_other_module_AST_identical':True,'state_work_cap_unchanged':65536}
def apply(runtime,original_manifest_path,candidate_file,output_manifest,receipt,*,original_archive_sha256):
 runtime=Path(runtime).absolute();original_manifest_path=Path(original_manifest_path).absolute();candidate_file=Path(candidate_file).absolute();output_manifest=Path(output_manifest).absolute();receipt=Path(receipt).absolute()
 for p in (runtime,original_manifest_path,candidate_file,output_manifest,receipt):assert not any(x.is_symlink() for x in (p,*p.parents))
 assert not output_manifest.exists() and not receipt.exists() and original_manifest_path!=output_manifest
 before=original_manifest_path.read_bytes();manifest=json.loads(before);assert manifest['runtime_archive_sha256']==original_archive_sha256=='af186700ee62edc61def314e6198227e7fa177f34a1536c750098c4349eae684'
 target=runtime/RELATIVE;old=target.read_bytes();new=candidate_file.read_bytes();assert hashlib.sha256(old).hexdigest()==ORIGINAL and hashlib.sha256(new).hexdigest()==CANDIDATE
 for name,pin in manifest['sources'].items():
  p=runtime/name;assert not p.is_symlink() and p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256']
 astproof=assert_only_predict_changed(old,new)
 preserve=output_manifest.parent/'original-persistent_forest-source-preserved.py'
 with preserve.open('xb') as f:f.write(old)
 patched=copy.deepcopy(manifest);patched['sources'][RELATIVE]={'bytes':len(new),'sha256':CANDIDATE}
 patched['verification_overlay']={'kind':'output_eligibility_before_state_reconstruction_v1','original_manifest_sha256':hashlib.sha256(before).hexdigest(),'original_runtime_archive_sha256':original_archive_sha256,'original_file_sha256':ORIGINAL,'actual_file_sha256':CANDIDATE,'changed_source':RELATIVE,'work_cap':65536,'model_inputs_budgets_and_tolerances_changed':False,'does_not_claim_original_archive_contains_overlay':True,'full_sequence_numeric_accepted':False}
 temporary=target.with_name(target.name+'.output-prefilter.tmp')
 with temporary.open('xb') as f:f.write(new)
 temporary.replace(target)
 for name,pin in patched['sources'].items():assert sha(runtime/name)==pin['sha256'] and (runtime/name).stat().st_size==pin['bytes']
 assert original_manifest_path.read_bytes()==before and sha(preserve)==ORIGINAL
 with output_manifest.open('x') as f:json.dump(patched,f,indent=2,allow_nan=False);f.write('\n')
 proof={'kind':'explicit_single_source_production_overlay_v1','actual_runtime_manifest_sha256':sha(output_manifest),'original_manifest_sha256':hashlib.sha256(before).hexdigest(),'original_source_sha256':ORIGINAL,'candidate_source_sha256':CANDIDATE,'source_count':len(patched['sources']),'all_original_runtime_sources_verified_before_overlay':True,'all_actual_runtime_sources_verified_after_overlay':True,'only_predict_AST_change':astproof,'preserved_original_source':str(preserve),'no_model_or_replay_invoked_by_overlay':True,'original_archive_preserved':True,'full_sequence_numeric_accepted':False,'full81_accepted':False}
 with receipt.open('x') as f:json.dump(proof,f,indent=2,allow_nan=False);f.write('\n')
 return proof
