"""Prepare metadata bindings for the optimized teacher; numerical oracles unchanged."""
import ast,hashlib,json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=P.parent.parent/'teacher-authorized-restart-20261011/four-A100-compact-20261020/portable-runtime-v2'
OUT=P/'full-independent-runtime'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):
 path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():assert path.read_bytes()==value,'existing candidate differs: '+name
 else:path.write_bytes(value)
plan=json.loads((P/'replacement-plan-candidate.json').read_text())
isolation=json.loads((OLD/'dependency-isolation-check.json').read_text())
assert isolation['all_oracles_imported'] and isolation['original_storage_access_denied']
for name,h in isolation['files'].items():assert sha(OLD/name)==h,name
OUT.mkdir(exist_ok=True)
unchanged=[]
for name in isolation['files']:
 if name.startswith('independent-storage-v2/') or name in ['collect_sequences.py','portable_sequence_factors_candidate.py','relocated_references.py','prepare_target_reference_bundle.py','target-reference-transport-inventory-20261021.json','join_portable_sequence_targets_candidate.py','check_portable_target_join_candidate.py']:
  write(name,(OLD/name).read_bytes());unchanged.append(name)
write('submission.json',(json.dumps({'task_id':'75f081a82a3a4d4eb115437c2e27e69c','plan':plan},indent=2)+'\n').encode())
write('teacher3407_combined_storage_candidate.py',(P/'teacher3407_combined_storage_candidate.py').read_bytes())
source=json.loads((OLD/'runtime-source-expectation.json').read_text());binding=json.loads((P.parent/'full-runtime-source-binding.json').read_text())
original={r['path']:r['original_sha256'] for r in binding['files'] if r['path'].endswith('.py')}
candidate={r['path']:r['candidate_sha256'] for r in binding['files'] if r['path'].endswith('.py')}
assert source['expected_runtime_sources']==original and len(original)==130
assert {n for n in original if original[n]!=candidate[n]}==set(plan['combined_storage_gate']['changed_sources'])
source['expected_runtime_sources']=candidate
source['combined_storage_source_binding_sha256']=plan['combined_storage_gate']['source_binding_sha256']
write('runtime-source-expectation.json',(json.dumps(source,indent=2)+'\n').encode())
collector=ast.parse((P/'collect_complete_optimized_teacher.py').read_text())
helper=next(n for n in collector.body if isinstance(n,ast.FunctionDef) and n.name=='validate_combined_source')
write('combined_binding.py',("TASK='75f081a82a3a4d4eb115437c2e27e69c'\n"+ast.unparse(helper)+'\n').encode())
s=(OLD/'verify_portable_sequence_targets_candidate.py').read_text()
s=s.replace('TASK_ID = "2642a57055da45d19d817b131d84fac1"','TASK_ID = "75f081a82a3a4d4eb115437c2e27e69c"')
s=s.replace('teacher3407-four-A100-compact-candidate.py','teacher3407_combined_storage_candidate.py')
s=s.replace('SOURCE_EXPECTATION_SHA = "c05da24aa0efdb1cc8c7a18d348ba1a2c961db6aee33fd3a6d78c6a1223a2baf"','SOURCE_EXPECTATION_SHA = "'+sha(OUT/'runtime-source-expectation.json')+'"')
needle='    events = read("events.json", {"hash": plan["events"]["sha256"],'
insert='''    assert sha(ROOT / 'combined_binding.py') == 'HELPER_SHA'
    from combined_binding import validate_combined_source
    gate = read('paired-gate-registered-readback.json')
    assert registry['replay-rank-admission']['hash'] == gate['archive_sha256']
    assert registry['replay-rank-admission']['content_size'] == gate['archive_bytes']
    validate_combined_source(source, plan, gate)
'''.replace('HELPER_SHA',sha(OUT/'combined_binding.py'))
assert s.count(needle)==1;s=s.replace(needle,insert+needle)
write('verify_portable_sequence_targets_candidate.py',s.encode())
old_ast=ast.parse((OLD/'verify_portable_sequence_targets_candidate.py').read_text());new_ast=ast.parse(s)
a={n.name:ast.dump(n,include_attributes=False) for n in old_ast.body if isinstance(n,ast.FunctionDef)}
b={n.name:ast.dump(n,include_attributes=False) for n in new_ast.body if isinstance(n,ast.FunctionDef)}
assert set(a)==set(b) and [n for n in a if a[n]!=b[n]]==['collection_binding']
manifest={str(p.relative_to(OUT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
report={'task_id':'75f081a82a3a4d4eb115437c2e27e69c','directory':str(OUT),'files':manifest,'unchanged_frozen_files':unchanged,'numerical_and_native_verifier_functions_AST_unchanged':[n for n in a if a[n]==b[n]],'runtime_source_hash_changes':plan['combined_storage_gate']['changed_sources'],'old_runtime_sources_matched':130,'source_identity_binding_only':True,'target_atol':1e-8,'target_rtol':1e-8,'factor_atol':1e-4,'factor_rtol':1e-4,'full46_reports_produced':0,'remote_environment_admitted':False,'submitted':False,'scientific_acceptance':False}
(P/'full-independent-entry-readiness.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='files'}))
