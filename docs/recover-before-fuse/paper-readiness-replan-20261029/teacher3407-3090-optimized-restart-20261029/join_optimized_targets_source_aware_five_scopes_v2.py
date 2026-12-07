"""Full46-only bridge: collected optimized targets plus original five scopes.

No numerical execution, report rewriting, task change or acceptance of a partial
cohort. Original five-scope and cross-scope functions are called unchanged.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,sys
HERE=Path(__file__).resolve().parent
FIVE=HERE.parent/'priority-source-aware-transition'
BASE=Path('/Volumes/Data/test/recover-before-fuse')
ORIGINAL_SIX_SHA='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
MANIFEST_SHA='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'

def ref(p):
 p=Path(p).absolute();assert not any(x.is_symlink() for x in [p,*p.parents])
 return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def ids(rows):
 result=[r['sequence_id'] for r in rows];assert len(result)==len(set(result))
 return set(result)
def full_coverage(five,target,expected):
 assert len(expected)==46 and ids(five)==ids(target)==set(expected)
 groups={p:[r for r in target if r['protocol']==p] for p in ['restored112_payload_cache','3090_jumps_once']}
 assert len(groups['restored112_payload_cache'])==1 and groups['restored112_payload_cache'][0]['sequence_id']=='0087'
 assert len(groups['3090_jumps_once'])==45 and all(r['sequence_id']!='0087' for r in groups['3090_jumps_once'])
 return groups

def validate_completed_target_join(proof,index_pin,binding_pin):
 assert proof['kind']=='teacher3407_original0087_and_optimized45_source_bound_join_v1'
 assert proof['sequences']==46 and proof['events']==7445 and proof['factor_rows']==223355 and proof['targets']==5560061
 assert proof['index_sha256']==index_pin['sha256'] and proof['execution_binding_sha256']==binding_pin['sha256']
 assert proof['production_source_counts']=={'75f081a82a3a4d4eb115437c2e27e69c':11,'832a23d19dec4ddab3aa07963e5f6b27':35}
 assert proof['actual_verifier_source_counts']=={'restored112_payload_cache':1,'3090_jumps_once':45}
 assert proof['all46_complete_reports_numerically_joined'] and proof['all_original_per_report_gates_preserved']
 assert proof['report_headers_rewritten'] is False and proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert set(proof['source_check_files'])=={'restored112_payload_cache','3090_jumps_once'}
 for pin in proof['source_check_files'].values():
  p=Path(pin['path']);assert ref(p)['sha256']==pin['sha256']
  assert json.loads(p.read_bytes())['all_original_per_report_assertions_preserved']==30
 return True

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--five-index',type=Path,required=True);ap.add_argument('--five-index-sha256',required=True);ap.add_argument('--target-index',type=Path,required=True);ap.add_argument('--target-index-sha256',required=True);ap.add_argument('--execution-binding',type=Path,required=True);ap.add_argument('--execution-binding-sha256',required=True);ap.add_argument('--completed-target-join',type=Path,required=True);ap.add_argument('--completed-target-join-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not sys.flags.optimize
 assert ref(FIVE/'join_original_six_scope_reports.py')['sha256']==ORIGINAL_SIX_SHA
 sys.path.insert(0,str(FIVE));import join_original_six_scope_reports as original
 sys.path.insert(0,str(HERE));import join_optimized_source_bound_reports as optimized
 sys.path.insert(0,str(HERE.parent/'full46-source-aware-five-scope-completion-20261030'))
 from source_aware_five_reports import five_report_values
 assert ref(HERE.parent/'full46-source-aware-five-scope-completion-20261030/source_aware_five_reports.py')['sha256']=='61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871'
 # Load and hash the original five-scope contracts. Their scientific functions
 # and reference bindings are neither adapted nor copied into a new oracle.
 base,data,pins,reference,unused_old_transport=original.load_contract()
 index_pin=ref(a.target_index);assert index_pin['sha256']==a.target_index_sha256
 five_pin=ref(a.five_index);assert five_pin['sha256']==a.five_index_sha256
 binding_pin=ref(a.execution_binding);assert binding_pin['sha256']==a.execution_binding_sha256
 target_join_pin=ref(a.completed_target_join);assert target_join_pin['sha256']==a.completed_target_join_sha256
 target=read(index_pin)['reports'];five=read(five_pin)['reports'];binding=read(binding_pin)
 expected=sorted(r['sequence_id'] for r in data['rows']);groups=full_coverage(five,target,expected)
 target_proof=read(target_join_pin);validate_completed_target_join(target_proof,index_pin,binding_pin)
 optimized.validate_binding(binding)
 new_manifest=read(dict(ref(HERE/'entry/candidate-input-manifest.json'),sha256=MANIFEST_SHA))
 strip=lambda d:{k:v for k,v in d.items() if k not in ('verification_source_chain','driver_pins')}
 assert strip(new_manifest)==strip(data),'original inputs/models/source rows must remain identical'
 out=a.output.absolute();assert out.is_relative_to(BASE) and out.parent.is_dir() and not out.exists()
 out.mkdir()
 repeated_source_checks=optimized.source_checks(groups,out)
 assert sum(v['subset']['labels'] for v in repeated_source_checks.values())==5560061
 by_sid={r['sequence_id']:r for r in target};joined=[]
 for record in five:
  sid=record['sequence_id'];context=original.sequence_context(base,data,reference,sid)
  receipt,values,five_refs,source_protocol=five_report_values(record,context,original)
  target_report=optimized.transport_report(by_sid[sid],binding,[s for s in expected if s!='0087'])
  original.cross_scope(target_report,values,context,reference)
  joined.append(dict(sequence_id=sid,source_task=context['sequence']['source_task'],database_sha256=context['sequence']['database']['sha256'],archive_sha256=context['sequence']['archive_sha256'],events=target_report['events'],labels=target_report['numeric']['labels'],factors=target_report['original_factors']['rows'],five_scope_receipt=record['receipt'],target_record=by_sid[sid],original_five_reports=five_refs,five_evidence_source_protocol=source_protocol,six_scopes_numerically_joined_for_this_exact_database=True))
 totals={k:sum(r[k] for r in joined) for k in ['events','labels','factors']};assert totals==dict(events=7445,labels=5560061,factors=223355)
 assert len(joined)==46 and {s:sum(r['source_task']==s for r in joined) for s in pins['expected']['production_source_counts']}==pins['expected']['production_source_counts']
 for pin in [index_pin,five_pin,binding_pin,target_join_pin]:assert ref(pin['path'])==pin
 result=dict(kind='teacher3407_optimized_targets_source_aware_five_scopes_full46_join_v2',at=datetime.datetime.now().astimezone().isoformat(),entry=ref(__file__),original_six_scope_helper=ref(FIVE/'join_original_six_scope_reports.py'),optimized_target_joiner=ref(HERE/'join_optimized_source_bound_reports.py'),five_index=five_pin,target_index=index_pin,execution_binding=binding_pin,completed_target_join=target_join_pin,sequences=joined,sequence_count=46,totals=totals,original_single_attempt_five_report_calls=45,already_qualified0056_cross_attempt_source_reader_calls=1,all_original_numeric_report_and_cross_scope_postconditions_preserved=True,source_aware_reader=ref(HERE.parent/'full46-source-aware-five-scope-completion-20261030/source_aware_five_reports.py'),complete46_six_scope_numeric_coverage=True,original_completed45_transport_requirement_preserved=True,original_report_headers_rewritten=False,numerical_oracle_reexecuted=False,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],full_teacher_scientific_acceptance=False,priority_training_admitted=False,formal_resource_comparison=False,full_A_K_complete=False)
 (out/'source-aware-six-scope-optimized-target-full46-join-v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(sequence_count=46,totals=totals,priority_training_admitted=False)))
if __name__=='__main__':main()
