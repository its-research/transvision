"""Offline controller gates; all subprocesses blocked, no real approvals or markers."""
from pathlib import Path
from unittest import mock
import ast,copy,hashlib,importlib.util,json,sys,tempfile
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tested_controller',P/'control_retry0010_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Marker(Exception):pass
cases=[]
with tempfile.TemporaryDirectory(dir=P,prefix='offline-fixtures-') as td:
 t=Path(td);target=t/'target.json';target.write_text('{}');proof=t/'proof.json';auth=t/'mock-authorization.json'
 good={'sequence':'0037','seed':1337,'actual_container_exit_code':0,'actual_SSH_exit_code':0,'original_six_numeric_oracles_passed':True,'all_small_outputs_and_source_SHA_read_back':True,'registered_original_archive_size_SHA_refreshed':True,'all7_original_source_members_current_SHA_reread':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'factor_rows':4358,'target_report':str(target),'target_report_SHA':m.sha(target)}
 auth.write_text(json.dumps({'approved':True,'direct_human_reply_received':True,'stage_manifest_SHA':m.sha(P/'source-stage-manifest.json'),'fixture_not_human_authorization':True}))
 original_open=Path.open
 def guarded(path,mode='r',*a,**kw):
  if any(x in mode for x in 'wax+'):
   assert path==P/'numeric-local-once-request.json';raise Marker()
  return original_open(path,mode,*a,**kw)
 def trial(name,value,expect,authorization=True):
  proof.write_text(json.dumps(value));argv=['controller','numeric','--output',str(t/(name+'.json')),'--qualified0037',str(proof)]
  if authorization:argv+=['--authorization',str(auth),'--authorization-sha256',m.sha(auth)]
  with mock.patch.object(sys,'argv',argv),mock.patch.object(Path,'open',guarded),mock.patch.object(m.subprocess,'run',side_effect=RuntimeError('NO NETWORK')),mock.patch.object(m.subprocess,'Popen',side_effect=RuntimeError('NO NETWORK')):
   try:m.main()
   except Marker:got='marker'
   except (AssertionError,KeyError):got='reject'
   else:raise AssertionError('unexpected return')
  assert got==expect,(name,got);cases.append(name)
 trial('valid_fixture_reaches_once_gate',good,'marker')
 trial('missing_authorization',good,'reject',False)
 for name,patch in [('wrong_sequence',{'sequence':'0010'}),('failed_terminal',{'actual_container_exit_code':1}),('failed_ssh',{'actual_SSH_exit_code':1}),('incomplete_oracles',{'original_six_numeric_oracles_passed':False}),('missing_readback',{'all_small_outputs_and_source_SHA_read_back':False}),('unrefreshed_archive',{'registered_original_archive_size_SHA_refreshed':False}),('source_not_rehashed',{'all7_original_source_members_current_SHA_reread':False}),('relaxed_semantics',{'semantic_ATOL_RTOL':[1e-6,1e-6]}),('relaxed_factors',{'factor_ATOL_RTOL':[1e-3,1e-3]}),('wrong_rows',{'factor_rows':4357}),('bad_target_sha',{'target_report_SHA':'0'*64})]:
  v=copy.deepcopy(good);v.update(patch);trial(name,v,'reject')
 # Exercise actual remote admission expressions, without running remote program.
 tree=ast.parse(m.REMOTE)
 expressions=[n for n in ast.walk(tree) if isinstance(n,ast.Assert) and ast.unparse(n.test) in ["admission['resource_admission_passed'] and admission['input_namespace_exists']","not active","prior_state['Status'] == 'exited' and (not prior_state['Running']) and (prior_state['ExitCode'] == 0)"]]
 assert len(expressions)==3,[ast.unparse(n.test) for n in expressions]
 code=compile(ast.fix_missing_locations(ast.Module(body=expressions,type_ignores=[])),'actual_remote_admission','exec')
 env={'admission':{'resource_admission_passed':True,'input_namespace_exists':True},'active':[],'prior_state':{'Status':'exited','Running':False,'ExitCode':0}}
 exec(code,copy.deepcopy(env));cases.append('remote_good_fixture')
 for name,group,key,value in [('low_resources','admission','resource_admission_passed',False),('missing_inputs','admission','input_namespace_exists',False),('prior_live','prior_state','Running',True),('prior_failed','prior_state','ExitCode',1),('prior_not_terminal','prior_state','Status','running')]:
  v=copy.deepcopy(env);v[group][key]=value
  try:exec(code,v)
  except AssertionError:pass
  else:raise AssertionError(name)
  cases.append(name)
 v=copy.deepcopy(env);v['active']=['existing-job']
 try:exec(code,v)
 except AssertionError:cases.append('active_task_preserved')
 else:raise AssertionError('live job admitted')
# Execute every remote authorization assertion with a numeric-attempt fixture.
authorization_asserts=[n for n in ast.walk(ast.parse(m.REMOTE)) if isinstance(n,ast.Assert) and any(isinstance(x,ast.Name) and x.id=='auth' for x in ast.walk(n.test))]
assert len(authorization_asserts)>=6
acode=compile(ast.fix_missing_locations(ast.Module(body=authorization_asserts,type_ignores=[])),'remote_authorization_gate','exec')
base_auth={'approved':True,'direct_human_reply_received':True,'scope':'original1337_retry0010_jumps_once_full_numeric_once','stage_manifest_SHA':'a'*64,'stage_count':1,'source_preflight_count':1,'execution_count':1,'preserve_current_tasks':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4]}
aenv={'auth':base_auth,'p':{'manifest_SHA':'a'*64}}
exec(acode,copy.deepcopy(aenv));cases.append('exact_new_once_authorization_accepts')
for name,key,value in [('old_consumed_scope_rejected','scope','original1337_retry0010_full_independent_numeric_once'),('unapproved','approved',False),('no_direct_reply','direct_human_reply_received',False),('wrong_stage_identity','stage_manifest_SHA','b'*64),('multiple_runs','execution_count',2),('live_preservation_missing','preserve_current_tasks',False),('relaxed_remote_semantics','semantic_ATOL_RTOL',[1e-6,1e-6]),('relaxed_remote_factors','factor_ATOL_RTOL',[1e-3,1e-3])]:
    env=copy.deepcopy(aenv);env['auth'][key]=value
    try:exec(acode,env)
    except AssertionError:cases.append(name)
    else:raise AssertionError(name)

assert not (P/'numeric-local-once-request.json').exists()
r={'controller_sha256':m.sha(P/'control_retry0010_once.py'),'cases':cases,'no_ssh':True,'no_container':True,'no_real_authorization':True,'no_real_attempt_marker':True,'real_numeric_execution':False}
with (P/'offline-control-results.json').open('x') as f:json.dump(r,f,indent=2)
print(json.dumps({'cases_passed':len(cases),'controller_sha256':r['controller_sha256']}))
