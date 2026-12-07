"""Materialize a new reviewable source family; never execute a numerical oracle."""
from pathlib import Path
import ast
import copy
import datetime
import difflib
import hashlib
import json

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent
REPO=PLAN.parents[2]
OLD=REPO/'docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/a100-full46-payload-cache-preparation-20261028/entry'
OUT=HERE/'entry'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,b):
    if isinstance(b,str):b=b.encode()
    with p.open('xb') as f:f.write(b)
def replace(source,old,new):
    assert source.count(old)==1,old[:120]
    return source.replace(old,new)
def dump(p,x):save(p,json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def main():
    assert not (HERE/'candidate-source-materialization.json').exists()
    assert sha(OLD/'verification-entry.py')=='65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75'
    assert sha(OLD/'run_mixed_teacher_numeric.py')=='9e54e2288ddf5148ae8cf8008e3f90c891332e5a6ccc2d83f74fb8412c4feab3'
    assert sha(OLD/'candidate-input-manifest.json')=='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
    original_files={p.name:sha(p) for p in OLD.iterdir() if p.is_file()}
    jumps=PLAN/'prefix-jumps-once-candidate/jumps_once.py'
    assert sha(jumps)=='ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'
    save(OUT/'jumps_once.py',jumps.read_bytes())
    helper_sha=sha(OUT/'teacher_jumps_scope.py')
    for name in ('verification-reader.py','original-input-manifest.json','prepare_mixed_numeric_manifest.py','validate_mixed_teacher_receipt.py','validate_mixed_native_provenance.py'):
        save(OUT/name,(OLD/name).read_bytes())
    original=(OLD/'verification-entry.py').read_text()
    before='''    with bind(database, row["sha256"], [
        (trajectory, PINS["trajectory.py"]), (trajectory.numeric, PINS["oracle.py"]),
    ]) as adapter:
        numeric = trajectory.numeric.verify_database(database, row["sha256"], progress=progress)
        trace = trajectory.verify_database(database, row["sha256"], progress=progress)
        assert adapter.open_count == 2'''
    added='''    scope_path = ROOT / "teacher_jumps_scope.py"
    assert sha(scope_path) == "HELPER_SHA"
    assert sha(ROOT / "jumps_once.py") == "JUMPS_SHA"
    scope_spec = importlib.util.spec_from_file_location("_teacher_structural_jumps_scope", scope_path)
    scope_module = importlib.util.module_from_spec(scope_spec)
    scope_spec.loader.exec_module(scope_module)
    with scope_module.installed(trajectory.numeric, progress) as structural:
'''.replace('HELPER_SHA',helper_sha).replace('JUMPS_SHA',sha(jumps))
    observed_before=replace(before,'        numeric = trajectory.numeric.verify_database','        structural["current_phase"] = "numeric"\n        numeric = trajectory.numeric.verify_database')
    observed_before=replace(observed_before,'        trace = trajectory.verify_database','        structural["current_phase"] = "trajectory"\n        trace = trajectory.verify_database')
    observed_before += '\n    structural["current_phase"] = "completed"'
    wrapped=added+'\n'.join('    '+line for line in observed_before.splitlines())
    candidate=replace(original,before,wrapped)
    candidate=replace(candidate,'return dict(identity, numeric=numeric, trajectory=trace, oracle_sources=PINS,','return dict(identity, numeric=numeric, trajectory=trace, oracle_sources=PINS,\n                structural_optimization=structural,')
    # Reversibility proves every old check, numerical expression and call stays.
    restored=replace(candidate,wrapped,before)
    restored=replace(restored,'return dict(identity, numeric=numeric, trajectory=trace, oracle_sources=PINS,\n                structural_optimization=structural,','return dict(identity, numeric=numeric, trajectory=trace, oracle_sources=PINS,')
    assert restored==original
    save(OUT/'verification-entry.py',candidate)
    entry_sha=sha(OUT/'verification-entry.py')
    old_driver=(OLD/'run_mixed_teacher_numeric.py').read_text()
    driver=old_driver.replace("ENTRY_SHA='65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75'",f"ENTRY_SHA='{entry_sha}'")
    driver=replace(driver,"P=Path(__file__).resolve().parent",f"JUMPS_SHA='{sha(jumps)}'\nJUMPS_SCOPE_SHA='{helper_sha}'\nP=Path(__file__).resolve().parent")
    driver=replace(driver,"chain['kind']=='explicit_payload_cache_verification_overlay_v1'","chain['kind']=='explicit_payload_cache_and_jumps_once_verification_overlay_v1'")
    driver=replace(driver,"assert set(chain['source_files'])=={'verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py'}","assert set(chain['source_files'])=={'verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py','jumps_once.py','teacher_jumps_scope.py'}\n assert chain['predecessor_manifest_sha256']=='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'\n assert chain['predecessor_entry_sha256']=='65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75'\n assert chain['source_files']['jumps_once.py']==JUMPS_SHA and chain['source_files']['teacher_jumps_scope.py']==JUMPS_SCOPE_SHA")
    driver=replace(driver,"effective['runtime/independent-storage-v2/compact_teacher_live_reader.py']=READER_SHA","effective['runtime/independent-storage-v2/compact_teacher_live_reader.py']=READER_SHA\n effective['runtime/jumps_once.py']=JUMPS_SHA\n effective['runtime/teacher_jumps_scope.py']=JUMPS_SCOPE_SHA")
    driver=replace(driver,"assert sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA and sha(root/'independent-storage-v2/compact_teacher_live_reader.py')==READER_SHA","assert sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA and sha(root/'independent-storage-v2/compact_teacher_live_reader.py')==READER_SHA\n for name,digest in [('jumps_once.py',JUMPS_SHA),('teacher_jumps_scope.py',JUMPS_SCOPE_SHA)]:\n  assert sha(P/name)==digest\n  with (root/name).open('xb') as f:f.write((P/name).read_bytes())\n  assert sha(root/name)==digest")
    save(OUT/'run_mixed_teacher_numeric.py',driver)
    old_join=(OLD/'join_mixed_teacher_numeric.py').read_text()
    validator='''def validate_optimization_report(report):
 s=report['structural_optimization']
 assert s['kind']=='teacher3407_jumps_once_structure_v1'
 assert s['jumps_sha256']==JUMPS_SHA and s['helper_sha256']==JUMPS_SCOPE_SHA
 assert s['frozen_oracle_sha256']==PINS['oracle.py']
 assert s['frozen_tree_sha256']=='24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
 assert s['numeric_results_cached'] is s['tree_validation_cached'] is False
 assert s['independent_numeric_recomputation_preserved'] is True
 assert s['semantic_ATOL_RTOL']==[1e-8,1e-8]
 p=s['transformation'];assert p['reverse_transform_full_AST_equals_original'] is True
 assert p['all_numeric_expressions_and_traversal_statements_unchanged'] is True
 assert p['original_assert_count']==p['candidate_assert_count']==12
 assert p['original_method_source_sha256']=='63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'
 assert p['repeated_ancestor_parse_sites']==2 and p['current_parse_sites']==1 and p['added_per_tree_parse_map']==1
 c=s['counts'];assert c['tree_verifications_started']==c['tree_verifications_completed']>0
 assert type(c['prefix_rows']) is int and c['prefix_rows']>=c['tree_verifications_completed']
 assert s['current_phase']=='completed' and set(s['label_counts'])=={'numeric','trajectory'}
 for phase in ('numeric','trajectory'):
  labels=s['label_counts'][phase]
  assert type(labels['started']) is int and type(labels['completed']) is int
  assert labels['started']==labels['completed']==report[phase]['labels']
 finite_nonnegative(s['wall_seconds']);finite_nonnegative(s['CPU_seconds'])

'''
    joined=replace(old_join,'from validate_mixed_teacher_receipt import EXPECTED_FACTOR_ROWS','from validate_mixed_teacher_receipt import EXPECTED_FACTOR_ROWS\nfrom run_mixed_teacher_numeric import JUMPS_SHA,JUMPS_SCOPE_SHA')
    joined=replace(joined,'def join(reports,data,manifest_sha):',validator+'def join(reports,data,manifest_sha):')
    joined=replace(joined,'  assert b==reference','  assert b==reference\n  validate_optimization_report(r)')
    # The original per-report loop is otherwise exactly the same AST.
    def loop(text):
        fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='join')
        return next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='reports')
    old_loop,new_loop=loop(old_join),copy.deepcopy(loop(joined));last=new_loop.body.pop()
    assert ast.unparse(last)=='validate_optimization_report(r)'
    assert ast.dump(old_loop,include_attributes=False)==ast.dump(new_loop,include_attributes=False)
    assert sum(isinstance(n,ast.Assert) for n in ast.walk(old_loop))==30
    save(OUT/'join_mixed_teacher_numeric.py',joined)
    data=json.loads((OLD/'candidate-input-manifest.json').read_bytes());original_data=copy.deepcopy(data)
    chain=data['verification_source_chain']
    chain.update(kind='explicit_payload_cache_and_jumps_once_verification_overlay_v1',candidate_entry_sha256=entry_sha,
        predecessor_manifest_sha256=sha(OLD/'candidate-input-manifest.json'),predecessor_entry_sha256=sha(OLD/'verification-entry.py'))
    chain['source_files']={name:sha(OUT/name) for name in ('verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py','jumps_once.py','teacher_jumps_scope.py')}
    chain['effective_runtime_files'].update({'runtime/verify_portable_sequence_targets_candidate.py':entry_sha,'runtime/jumps_once.py':sha(jumps),'runtime/teacher_jumps_scope.py':helper_sha})
    data['driver_pins']['run_mixed_teacher_numeric.py']=sha(OUT/'run_mixed_teacher_numeric.py')
    excluded={'verification_source_chain','driver_pins'}
    assert {k:v for k,v in data.items() if k not in excluded}=={k:v for k,v in original_data.items() if k not in excluded}
    assert {k:v for k,v in data['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in original_data['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
    dump(OUT/'candidate-input-manifest.json',data)
    for p in OUT.glob('*.py'):compile(p.read_bytes(),str(p),'exec',dont_inherit=True,optimize=0)
    for name,expected in original_files.items():assert sha(OLD/name)==expected
    for name,old in [('verification-entry.py',original),('run_mixed_teacher_numeric.py',old_driver),('join_mixed_teacher_numeric.py',old_join)]:
        save(HERE/(name+'.patch'),''.join(difflib.unified_diff(old.splitlines(True),(OUT/name).read_text().splitlines(True),fromfile='original/'+name,tofile='candidate/'+name)))
    pins={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.iterdir() if p.is_file()}
    dump(HERE/'candidate-source-materialization.json',dict(at=datetime.datetime.now().astimezone().isoformat(),kind='teacher3407_jumps_once_explicit_source_family_preparation_v1',
      original_entry_directory=str(OLD),original_files=original_files,candidate_files=pins,
      verification_entry_reversible_to_original_exact_bytes=True,original_30_per_report_assertions_AST_unchanged=True,
      production_inputs_models_events_archives_budget_unchanged=True,production_sources={'75f081a82a3a4d4eb115437c2e27e69c':11,'832a23d19dec4ddab3aa07963e5f6b27':35},
      semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],parallel_sequences_required=8,CUDA_disabled_required=True,
      parallelism_authority='Parent relayed current human optimization/restart authorization and 112 logical CPU/270GB host resource review; eight independent whole-sequence processes, BLAS1 and each sequence traversal unchanged',
      frozen_numeric_oracle_files_modified=False,bytecode_files_written=False,numerical_execution=False,
      local_full0087_pair_complete=False,Linux_qualification_complete=False,publication_started=False,remote_tasks_modified=False,
      candidate_is_not_admitted=True,automatic_retry=False))
    print(json.dumps({'manifest_sha256':sha(OUT/'candidate-input-manifest.json'),'candidate_files':pins,'candidate_is_not_admitted':True},indent=2))

if __name__=='__main__':main()
