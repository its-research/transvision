"""Synthetic metadata linkage checks; no experiment data recomputation."""
import copy,hashlib,json
from pathlib import Path
from collect_complete_optimized_teacher import validate_combined_source,ROOT,TASK,FROZEN_SHA
plan=json.loads((ROOT/'replacement-plan-candidate.json').read_text());spec=plan['combined_storage_gate'];H='a'*64
result={'paired_prefix_passed':True,'full46_teacher_accepted':False,'source_binding_sha256':spec['source_binding_sha256'],'paired_parity_sha256':H,'independent_targets_sha256':H}
source={'combined_storage_optimization':{'source_binding_sha256':spec['source_binding_sha256'],'changed_sources':spec['changed_sources'],'original_runtime_bootstrap_sha256':spec['original_runtime_bootstrap_sha256'],'gate':result}}
gate={'task_id':TASK,'registered_Linux_reports_and_output_provenance_verified':True,'events':8,'full46_teacher_accepted':False,'priority_training_admitted':False,'members':{'combined-storage-admission/'+n:{'sha256':H} for n in ['paired-parity.json','independent-targets.json']}}
assert validate_combined_source(source,plan,gate)
passed=['exact_optimized_source_and_gate_join']
def reject(name,mutate):
 s,g=copy.deepcopy(source),copy.deepcopy(gate);mutate(s,g)
 try:validate_combined_source(s,plan,g)
 except (AssertionError,KeyError):passed.append(name)
 else:raise AssertionError(name)
reject('old_task_report',lambda s,g:g.update(task_id='2642a57055da45d19d817b131d84fac1'))
reject('unread_report',lambda s,g:g.update(registered_Linux_reports_and_output_provenance_verified=False))
reject('wrong_scope',lambda s,g:g.update(events=7445))
reject('premature_teacher_acceptance',lambda s,g:g.update(full46_teacher_accepted=True))
reject('wrong_runtime_binding',lambda s,g:s['combined_storage_optimization'].update(source_binding_sha256='b'*64))
reject('missing_optimization',lambda s,g:s.pop('combined_storage_optimization'))
reject('different_changes',lambda s,g:s['combined_storage_optimization'].update(changed_sources={}))
reject('wrong_original_producer',lambda s,g:s['combined_storage_optimization'].update(original_runtime_bootstrap_sha256='b'*64))
reject('different_independent_report',lambda s,g:s['combined_storage_optimization']['gate'].update(independent_targets_sha256='b'*64))
report={'checks':passed,'count':len(passed),'metadata_only':True,'remote_teacher_accepted':False,'collector_sha256':hashlib.sha256((ROOT/'collect_complete_optimized_teacher.py').read_bytes()).hexdigest(),'frozen_coverage_and_archive_validator_sha256':FROZEN_SHA}
(ROOT/'complete-collection-binding-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
