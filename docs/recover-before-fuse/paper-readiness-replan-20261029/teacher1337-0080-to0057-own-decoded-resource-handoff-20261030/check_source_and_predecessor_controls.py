"""Actual scope gate and current bindings; synthetic completed reports never persisted."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('current_handoff',P/'check_handoff.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=json.loads((P/'readiness.json').read_bytes());current=m.verify_current_binding(r);m.verify_predecessor_source_bridge(r)
a=json.loads(Path(r['original_conditional_human_approval']['path']).read_bytes());s=json.loads(Path(r['series_human_approval']['path']).read_bytes());sha=r['predecessor_contract']['sha256']
p=dict(sequence='0080',seed=1337,events=145,factor_rows=3218,actual_container_exit_code=0,actual_SSH_exit_code=0,contract_SHA=sha,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],automatic_retry=False,full46_accepted=False,original_factor_report=dict(rows=3218,atol=1e-4,rtol=1e-4))
for k in ['all_small_outputs_and_source_SHA_read_back','source_gzip_full_SHA_reread_on112','registered_original_archive_size_SHA_refreshed','all7_original_source_members_current_SHA_reread','original_six_numeric_oracles_passed','source_preserved']:p[k]=True
o=dict(container_identity=dict(Id=m.EXPECTED_CONTAINER),state=dict(Status='exited',Running=False,ExitCode=0));report=dict(unchanged_six_oracles_complete=True,sequence_id='0080',seed=1337,task_id=m.SOURCE,contract_sha256=sha,numeric=dict(targets=dict(events=145),causal=dict(observations=3218)))
checks=['actual source identity and current0057three-guard-only source replacement verified']
result=m.validate(p,o,a,s,report,sha);assert result['same_first_attempt_slot'] and not result['stage_permitted_without_fresh_resources'] and not result['new_numeric_run_started'];checks.append('synthetic complete predecessor accepted but fresh resource admission still required')
cases=[('running predecessor',lambda p,o,a,s,z:o['state'].update(Status='running',Running=True)),('failed predecessor',lambda p,o,a,s,z:o['state'].update(ExitCode=1)),('wrong container',lambda p,o,a,s,z:o['container_identity'].update(Id='other')),('missing sourceSHA',lambda p,o,a,s,z:p.update(all7_original_source_members_current_SHA_reread=False)),('incomplete oracle set',lambda p,o,a,s,z:p.update(original_six_numeric_oracles_passed=False)),('wrong sequence proof',lambda p,o,a,s,z:p.update(sequence='0055')),('wrong proof contract',lambda p,o,a,s,z:p.update(contract_SHA='0'*64)),('wrong factor rows',lambda p,o,a,s,z:p['original_factor_report'].update(rows=3350)),('looser semantic tolerance',lambda p,o,a,s,z:p.update(semantic_ATOL_RTOL=[1e-7,1e-7])),('looser factor tolerance',lambda p,o,a,s,z:p['original_factor_report'].update(rtol=1e-3)),('wrong human question',lambda p,o,a,s,z:a.update(question_item_id='other')),('wrong human answer',lambda p,o,a,s,z:a.update(answer='not approval')),('extra individual execution',lambda p,o,a,s,z:a.update(execution_count=2)),('series not human',lambda p,o,a,s,z:s.update(direct_human_message_received=False)),('wrong series scope',lambda p,o,a,s,z:s.update(source_task='other')),('changed series tolerances',lambda p,o,a,s,z:s.update(semantic_ATOL_RTOL=[1e-6,1e-6])),('lost predecessor condition',lambda p,o,a,s,z:s.update(keep_existing_predecessor_terminal_and_preservation_conditions=False)),('wrong report source',lambda p,o,a,s,z:z.update(task_id='other')),('partial report events',lambda p,o,a,s,z:z['numeric']['targets'].update(events=177)),('partial report factors',lambda p,o,a,s,z:z['numeric']['causal'].update(observations=3350))]
for name,mutate in cases:
 pp,oo,aa,ss,zz=copy.deepcopy((p,o,a,s,report));mutate(pp,oo,aa,ss,zz)
 try:m.validate(pp,oo,aa,ss,zz,sha)
 except (AssertionError,KeyError,StopIteration):checks.append(name+' rejected')
 else:raise AssertionError('bad predecessor/scope accepted '+name)
for key,value in [('already_running_do_not_duplicate',True),('execution_count',2),('existing_individual_grants_alias_same_slot_not_additional_attempts',False),('automatic_retry_after_new_failure',True)]:
 ss=copy.deepcopy(s);slot=next(t for t in ss['slots'] if t['sequence']=='0057');slot[key]=value
 try:m.validate(p,o,a,ss,report,sha)
 except AssertionError:checks.append('series slot '+key+' rejected')
 else:raise AssertionError('bad once slot admitted '+key)
for field in ['current_next_runner','current_preparation']:
 rr=copy.deepcopy(r);rr[field]['sha256']='0'*64
 try:m.verify_current_binding(rr)
 except AssertionError:checks.append('changed '+field+' SHA rejected')
 else:raise AssertionError('bad source pin admitted')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,synthetic_successful_predecessor_never_written_as_real_proof=True,actual_current_candidate_files_verified=True,remote_or_task_calls=0,resources_not_refreshed=True,numerical_execution=False,stage_or_execution_count_consumed=0,current_preparation=r['current_preparation'],entry_sha256=hashlib.sha256((P/'check_handoff.py').read_bytes()).hexdigest())
with (P/'predecessor-current-binding-software-controls.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),remote_calls=0,stage_or_numeric_calls=0)))
