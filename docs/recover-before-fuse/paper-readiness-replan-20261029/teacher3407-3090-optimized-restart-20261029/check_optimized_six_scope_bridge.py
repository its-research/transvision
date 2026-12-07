"""Read-only metadata controls of the new full46 bridge. No numeric replay."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json,sys
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bridge',P/'join_optimized_targets_original_five_scopes.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def ok(name,fn,reject=False):
 try:fn()
 except (AssertionError,KeyError):
  if not reject:raise
 else:
  if reject:raise AssertionError('invalid metadata accepted '+name)
 checks.append(dict(name=name,passed=True))
expected=sorted(r['sequence_id'] for r in json.loads((P/'entry/candidate-input-manifest.json').read_text())['rows'])
five=[dict(sequence_id=s) for s in expected];targets=[dict(sequence_id=s,protocol='restored112_payload_cache' if s=='0087' else '3090_jumps_once') for s in expected]
ok('full_original46_IDs_and_exact45pluspilot_protocol_coverage',lambda:m.full_coverage(five,targets,expected))
for label,mutate in [('partial45',lambda f,t:f.pop()),('duplicateID',lambda f,t:f.__setitem__(0,f[1])),('wrongpilot',lambda f,t:t[next(i for i,x in enumerate(t) if x['sequence_id']=='0087')].update(protocol='3090_jumps_once')),('wrongnewprotocol',lambda f,t:t[0].update(protocol='a100_payload_cache')),('wrongsourceSID',lambda f,t:t[0].update(sequence_id='9999'))]:
 f,t=copy.deepcopy(five),copy.deepcopy(targets);mutate(f,t);ok('reject_'+label,lambda f=f,t=t:m.full_coverage(f,t,expected),True)
ok('reject_partial_target_join_as_full',lambda:m.validate_completed_target_join(dict(kind='partial'),{},{}),True)
# Exercise unchanged original functions on actual accepted inputs, but never
# invoke the bridge's full46 main or issue new acceptance for partial cohorts.
sys.path.insert(0,str(m.FIVE));import join_original_six_scope_reports as original
assert m.ref(m.FIVE/'join_original_six_scope_reports.py')['sha256']==m.ORIGINAL_SIX_SHA
base,data,pins,reference,_=original.load_contract()
for sid,receipt_path,target_path in [
 ('0087',m.FIVE/'first0087-original-five-scopes-20261029T170831/complete-five-scope-readback.json',original.original.TARGET),
 ('0016',m.FIVE/'remaining36-five-scope-first-attempts-20261029/sequence0016/complete-five-scope-readback.json',None)]:
 if target_path is None:
  snapshot=json.loads((P/'dispatch/incremental-report-readback/snapshot-20261030T173955082411.json').read_text());target_path=Path(snapshot['downloaded']['independent-targets-'+sid]['path'])
 context=original.sequence_context(base,data,reference,sid)
 receipt,values,completed=original.five_reports(dict(sequence_id=sid,receipt=m.ref(receipt_path)),context)
 report=json.loads(target_path.read_bytes());original.cross_scope(report,values,context,reference)
 checks.append(dict(name='actual'+sid+'_unchanged_five_scope_and_sameDB_crosschecks',passed=True,source_task=report['source_task'],events=report['events'],labels=report['numeric']['labels'],factor_rows=report['original_factors']['rows'],no_new_numeric_execution=True))
 for label,alter in [('database',lambda x:x.update(database_sha256='0'*64)),('tolerance',lambda x:x['numeric'].update(atol=1e-7)),('factor_reference',lambda x:x['original_factors']['reference_binding'].update(final_model_sha256='0'*64))]:
  r=copy.deepcopy(report);alter(r);ok('reject_actual'+sid+'_'+label,lambda r=r:original.cross_scope(r,values,context,reference),True)
source=(P/'join_optimized_targets_original_five_scopes.py').read_text();ast.parse(source)
assert source.count('original.five_reports(')==source.count('original.cross_scope(')==1 and source.count('optimized.source_checks(')==1
ok('unchanged_original_functions_and_both_original30_source_families_required',lambda:None)
result=dict(kind='full46_optimized_targets_original_five_scope_bridge_software_controls_v1',at=datetime.datetime.now().astimezone().isoformat(),all_passed=True,checks=checks,bridge=m.ref(P/'join_optimized_targets_original_five_scopes.py'),original_five_scope_helper=m.ref(m.FIVE/'join_original_six_scope_reports.py'),full46_bridge_executed=False,new_scientific_sequence_acceptance=0,full_task_terminal_requirement_waived=False,new_numeric_or_model_execution=False,priority_training_admitted=False)
(P/'optimized-six-scope-bridge-software-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(all_passed=True,checks=len(checks),full46_executed=False,new_numeric_execution=False)))
