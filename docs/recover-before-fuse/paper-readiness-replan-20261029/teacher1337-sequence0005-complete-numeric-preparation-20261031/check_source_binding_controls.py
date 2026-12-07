"""Exercise real batch provenance and rejection paths; no numerical imports."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,datetime
P=Path(__file__).resolve().parent

def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
c=json.loads((P/'first0005-complete-cache-candidate-contract.json').read_text())
s=json.loads((P/'source_preparation.json').read_text());t=json.loads((P/'source_terminal.json').read_text())
spec=importlib.util.spec_from_file_location('bound_batch',P/'batch_source_admission.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert sha(P/'batch_source_admission.py')==c['reader_sources']['batch_source_admission.py']['sha256']
files=m.admit_batch_source(s,t,c);assert len(files)==7
checks=['actual original rank4 batch accepted']
mutations=[('wrong_sequence',lambda a,b,d:d.update(sequence_id='0037')),
 ('wrong_seed',lambda a,b,d:d.update(seed=3407)),
 ('wrong_task',lambda a,b,d:d.update(task_id='other')),
 ('wrong_event_count',lambda a,b,d:d.update(expected_events=c['expected_events']+1)),
 ('wrong_factor_count',lambda a,b,d:d.update(expected_factor_rows=c['expected_factor_rows']+1)),
 ('wrong_archive_SHA',lambda a,b,d:d.update(archive_sha256='0'*64)),
 ('wrong_archive_bytes',lambda a,b,d:d.update(archive_bytes=1)),
 ('wrong_rank',lambda a,b,d:b['contract'].update(rank=t['contract']['rank']+1)),
 ('failed_SSH',lambda a,b,d:b.update(actual_SSH_exit_code=1)),
 ('missing_registered_recheck',lambda a,b,d:b.update(registered_identity_before_and_after_passed=False)),
 ('missing_member_SHA',lambda a,b,d:b['result'].update(all_selected_original_member_SHA_reread=False)),
 ('incomplete_archive_members',lambda a,b,d:b['result']['whole_archive_proof'].update(all_original_file_members_SHA_passed=t['contract']['all_original_file_members_to_verify']-1)),
 ('missing_directory',lambda a,b,d:b['result']['whole_archive_proof'].update(all_original_directory_members_checked=t['contract']['all_original_directory_members_to_verify']-1)),
 ('duplicate_selected_member',lambda a,b,d:b['result']['files'].__setitem__(0,b['result']['files'][1])),
 ('wrong_registered_member_SHA',lambda a,b,d:b['contract']['selected_members']['rank-4/0005/sequence-0.sqlite'].update(sha256='0'*64)),
 ('wrong_streamed_member_SHA',lambda a,b,d:next(x for x in b['result']['whole_archive_proof']['selected_members'] if x['name']=='rank-4/0005/plan.json').update(sha256='0'*64)),
 ('wrong_sequence_files',lambda a,b,d:a['original_files'].pop()),
 ('wrong_database',lambda a,b,d:a['database'].update(sha256='0'*64)),
 ('wrong_source_receipt_binding',lambda a,b,d:a['source_receipt'].update(sha256='0'*64)),
 ('source_claims_numeric_execution',lambda a,b,d:b.update(numeric_execution=True))]
for name,fn in mutations:
 a,b,d=copy.deepcopy((s,t,c));fn(a,b,d)
 try:m.admit_batch_source(a,b,d)
 except (AssertionError,KeyError,TypeError):checks.append(name+' rejected')
 else:raise AssertionError('tampered source admitted: '+name)
runner=(P/c['runner']['name']).read_text();assert sha(P/c['runner']['name'])==c['runner']['sha256'];tree=ast.parse(runner)
old=Path(json.loads((P/'candidate-stage-manifest.json').read_text())['original_runner']['path']).read_text()
def body(src,name):return ast.dump(next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
assert body(runner.replace('0005','0037').replace('12287','4358'),'independent_original_factors')==body(old,'independent_original_factors');checks.append('factor numerical function AST unchanged after only sequence and row-count substitution')
for name in ['full_inputs','runtime_contract']:
 assert body(runner,name)==body(old,name);checks.append(name+' function AST unchanged')
for k,v in c['metadata'].items():
 p=P/v['name'];assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256']
checks.append('all candidate metadata full SHA verified')
assert all(x not in runner for x in ['CUDA_VISIBLE_DEVICES','setaffinity','setrlimit','OMP_NUM_THREADS=','OPENBLAS_NUM_THREADS=']);checks.append('no new GPU mask CPU RAM affinity or BLAS environment mutation')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),actual_source_acceptance_is_provenance_only=True,full_numerical_oracles_executed=False,source_staging=False,execution_authority_inferred=False,candidate_contract_SHA=sha(P/'first0005-complete-cache-candidate-contract.json'),candidate_runner_SHA=sha(P/c['runner']['name']),source_admission_SHA=sha(P/'batch_source_admission.py'),original_tolerances_preserved=True)
with (P/'source-binding-offline-controls.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),record=str(P/'source-binding-offline-controls.json'),numerical_execution=False)))
