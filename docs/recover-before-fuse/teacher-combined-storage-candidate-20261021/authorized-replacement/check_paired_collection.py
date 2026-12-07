"""Synthetic metadata only: reject broken report/output/source joins and unsafe archives."""
import copy,hashlib,io,json,tarfile,tempfile
from pathlib import Path
from collect_paired_gate import validate,scan_archive,ROOT,P
plan=json.loads((P/'replacement-plan-candidate.json').read_text());pins=json.loads((P/'prefix-oracle-source-pins.json').read_text());binding=json.loads((P.parent/'full-runtime-source-binding.json').read_text())
H='a'*64;members={ROOT+'inputs/'+n:dict(v) for n,v in plan['combined_storage_gate']['members'].items()};docs={}
semantic={'configuration':plan['configuration'],'expected_events':8,'expected_sequences':['0000']}
parity=dict(prefix_parity_passed=True,events=8,input_plan=semantic,predictions_exact=True,audit_targets_actions_factors_exact=True,witnesses_fully_decoded_bytes_and_SHA_equal=True,audit_chain_validated_separately=True,teacher_target_rows_compared=1,full_teacher_acceptance=False,measurements=[])
independent=dict(comparison_sha256=H,sequence='0000',events=8,atol=1e-8,rtol=1e-8,independent_target_recomputation_passed=True,independent_trajectory_passed=True,full46_teacher_accepted=False,full_A_K_accepted=False,priority_training_admitted=False,source_pins=pins,original_plan_sha256='235397f9a2fb3c3cf8f8cd068bc21f65f22d9cd36255a27f96234a379b7c4644',results={})
for variant in ['original','candidate']:
 receipt=dict(fixture=False,status='software_replay_completed',completed_events=8,completed_sequences=['0000'],databases={'0000':{'path':'sequence-0.sqlite','sha256':H}},files={'predictions.jsonl':H})
 side=dict(semantic,source_sha256={r['path']:r[variant+'_sha256'] for r in binding['files'] if (r['path'].startswith('transvision/models/event_track_v2x/') and r['path'].endswith('.py')) or r['path']=='tools/event_track_v2x/persistent_mht_tracking.py'})
 measure=dict(variant=variant,receipt_sha256=H,source_binding_sha256=plan['combined_storage_gate']['source_binding_sha256'])
 parity['measurements'].append(measure)
 result=dict(database_sha256=H,sequence_id='0000',events=8,scientific_acceptance=False)
 for kind in ['numeric','trajectory']:result[kind]=dict(events=8,database_sha256=H,atol=1e-8,rtol=1e-8,labels=1,all_18_features_and_signed_targets_independently_recomputed=True)
 independent['results'][variant]={'result':result}
 for name,value in [('receipt.json',receipt),('plan.json',side),('comparison-side-measurement.json',measure)]:docs[ROOT+variant+'/'+name]=value
 for name in ['receipt.json','sequence-0.sqlite','predictions.jsonl']:members[ROOT+variant+'/'+name]={'bytes':1,'sha256':H}
docs[ROOT+'gate-result.json']=dict(paired_prefix_passed=True,full46_teacher_accepted=False,paired_parity_sha256=H,independent_targets_sha256=H,source_binding_sha256=plan['combined_storage_gate']['source_binding_sha256'])
docs[ROOT+'paired-parity.json']=parity;docs[ROOT+'independent-targets.json']=independent
for name in ['paired-parity.json','independent-targets.json']:members[ROOT+name]={'bytes':1,'sha256':H}
assert validate(members,docs,plan,pins)['full46_teacher_accepted'] is False
passed=['valid_metadata_join_no_science_claim']
def reject(name,mutate):
 m,d=copy.deepcopy(members),copy.deepcopy(docs);mutate(m,d)
 try:validate(m,d,plan,pins)
 except (AssertionError,KeyError):passed.append(name)
 else:raise AssertionError(name)
reject('database_changed',lambda m,d:m[ROOT+'candidate/sequence-0.sqlite'].update(sha256='b'*64))
reject('prediction_changed',lambda m,d:m[ROOT+'candidate/predictions.jsonl'].update(sha256='b'*64))
reject('report_not_bound',lambda m,d:d[ROOT+'gate-result.json'].update(independent_targets_sha256='b'*64))
reject('relaxed_tolerance',lambda m,d:d[ROOT+'independent-targets.json']['results']['candidate']['result']['numeric'].update(atol=1e-4))
reject('broad_acceptance_claim',lambda m,d:d[ROOT+'independent-targets.json'].update(full46_teacher_accepted=True))
reject('wrong_sequence',lambda m,d:d[ROOT+'candidate/receipt.json'].update(completed_sequences=['0002']))
reject('oracle_source_changed',lambda m,d:m[ROOT+'inputs/teacher-combined-storage-candidate-20261021/authorized-replacement/'+next(iter(pins))].update(sha256='b'*64))
reject('wrong_report_scope',lambda m,d:d[ROOT+'paired-parity.json'].update(events=46))
with tempfile.TemporaryDirectory() as directory:
 for case,name,kind in [('traversal','combined-storage-admission/../escape',tarfile.REGTYPE),('symlink','combined-storage-admission/link',tarfile.SYMTYPE),('wrong_root','outside/file',tarfile.REGTYPE),('missing_reports','combined-storage-admission/only',tarfile.REGTYPE)]:
  path=Path(directory)/(case+'.tar.gz')
  with tarfile.open(path,'w:gz') as tar:
   info=tarfile.TarInfo(name);info.type=kind;info.size=0;info.linkname='/tmp/elsewhere' if kind==tarfile.SYMTYPE else '';tar.addfile(info,io.BytesIO())
  try:scan_archive(path)
  except AssertionError:passed.append(case)
  else:raise AssertionError(case)
report={'checks':passed,'count':len(passed),'synthetic_metadata_only':True,'remote_gate_accepted':False,'full46_teacher_accepted':False,'collector_sha256':hashlib.sha256((P/'collect_paired_gate.py').read_bytes()).hexdigest()}
(P/'paired-collection-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
