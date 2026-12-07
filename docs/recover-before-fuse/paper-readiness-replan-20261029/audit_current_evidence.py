"""Revalidate named acceptance receipts and derive scoped coverage; no numerical replay."""
import datetime, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
LEDGER = ROOT / 'docs/recover-before-fuse/full-A-K-post-optimized-audit-reconciliation-20261021.json'
INDEX_ROOT = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027'
KEYS = [
 'main_forest_1337_3407_existing_semantic_evidence', 'current_full_output_audit',
 'BC_V2V_current_input_model_runtime_source_identity_bridge_20261027',
 'C_SPD_existing_three_models_current_teacher_reference_byte_bridge_20261027',
 'native_public_method_paper_table_protocol_reconciliation_v2_20261025',
 'native_J_remaining_scope_reconciled_to_current_proofs_20261025',
 'Long_SCOPE_latest_asset_and_native_protocol_review_20261027',
 'V2V_first_five_qualified_native_evaluation_input_bindings_20261027',
 'V2V_locked_environment_exact_source_identity_20261028T2053',
 'V2V_unit5_failed_original_capacity_guard_current_20261028',
 'V2V_unit5_preallocation_guard_conditional_bound_20261028',
 'V2V_unit5_conditional_giant_component_merge_bound_20261028',
 'SparseCoop_original_Linux_boundary_authorized_execution_20261029',
]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''): h.update(block)
 return h.hexdigest()

def refs(value, label):
 if isinstance(value,list):
  for i,item in enumerate(value): yield from refs(item,label+'/'+str(i))
 elif isinstance(value,dict):
  for key,path in value.items():
   if not isinstance(path,str) or not path.startswith(('/Users/','/Volumes/')): continue
   candidates=[key+'_sha256',key+'_SHA',key+'_sha']
   if key=='path': candidates=['sha256','SHA','hash']+candidates
   if key in ['receipt','report','evidence','review']: candidates += ['sha256']
   for candidate in candidates:
    digest=value.get(candidate)
    if isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest):
     yield dict(role=label+'/'+key,path=path,expected_sha256=digest);break
  for key,item in value.items():
   if isinstance(item,(dict,list)): yield from refs(item,label+'/'+key)

def main():
 ledger=json.loads(LEDGER.read_bytes())
 sources={key:ledger[key] for key in KEYS}
 index_paths={
  'teacher1337':INDEX_ROOT/'original1337-ten-targets-ten-factors-current-source-join-20261028.json',
  'teacher3407':INDEX_ROOT/'teacher3407-current-candidate-full0087-scoped-index-20261028.json',
 }
 indices={k:json.loads(p.read_bytes()) for k,p in index_paths.items()}
 sources.update(indices)
 checks=[];seen={}
 for role,obj in sources.items():
  for row in refs(obj,role):
   key=(row['path'],row['expected_sha256'])
   if key in seen:
    seen[key]['also_referenced_by'].append(row['role']);continue
   p=Path(row['path']);result=dict(row,also_referenced_by=[])
   try:
    size=p.stat().st_size
    if size>64*1024**2:raise ValueError('outside bounded receipt-only reread: '+str(size))
    result.update(bytes=size,actual_sha256=sha(p))
    result['passed']=result['actual_sha256']==result['expected_sha256']
   except Exception as e:result.update(passed=False,error=repr(e))
   checks.append(result);seen[key]=result
 t=indices['teacher1337'];rows=t['rows']
 if len(rows)!=46 or len({r['sequence'] for r in rows})!=46:raise ValueError('teacher1337 full source scope changed')
 accepted=[r for r in rows if r['scoped_target_report_joined'] and r['factor_parity_accepted']]
 coverage={'teacher1337':{'full_source_sequences':len(rows),'qualified_sequences':len(accepted),
  'qualified_ids':[r['sequence'] for r in accepted],
  'qualified_events':sum(r['events'] for r in accepted),
  'qualified_labels':sum(r['teacher_model_improvement_labels'] for r in accepted),
  'qualified_factor_rows':sum(r['original_final_model_forward_rows'] for r in accepted),
  'required_factor_rows':sum(r['original_final_model_forward_rows'] for r in rows),
  'remaining_ids':[r['sequence'] for r in rows if r not in accepted]}}
 c=coverage['teacher1337']
 if (c['qualified_sequences'],c['qualified_events'],c['qualified_labels'],c['qualified_factor_rows'],c['required_factor_rows'])!=(10,1055,832675,29333,229212):raise ValueError('teacher1337 index count mismatch')
 u=indices['teacher3407'];cases=u['represented_cases']
 coverage['teacher3407']={'qualified_sequences':len(cases),'qualified_ids':[r['sequence'] for r in cases],
  'qualified_events':sum(r['events'] for r in cases),'qualified_labels':sum(r['labels'] for r in cases),
  'qualified_factor_rows':sum(r['factors'] for r in cases),'required_factor_rows':u['required_full_factor_rows'],
  'remaining_ids':u['other45_not_represented_in_this_index']}
 if len(cases)!=1 or len(u['other45_not_represented_in_this_index'])!=45 or u['required_full_factor_rows']!=223355:raise ValueError('teacher3407 scope changed')
 if any(r['factor_report']['atol']!=1e-4 or r['factor_report']['rtol']!=1e-4 for r in accepted):raise ValueError('factor tolerance differs')
 result={'at':datetime.datetime.now().astimezone().isoformat(),
  'scope':'Full SHA reread of named immutable acceptance receipts and direct teacher report references; no raw database, prediction or numerical replay',
  'ledger_snapshot_sha256':sha(LEDGER),'original_goal_fully_achieved':False,
  'receipt_files':len(checks),'receipt_bytes':sum(r.get('bytes',0) for r in checks),
  'all_selected_receipt_SHA_passed':all(r['passed'] for r in checks),'checks':checks,'coverage':coverage,
  'index_identity':{k:{'path':str(p),'sha256':sha(p)} for k,p in index_paths.items()},
  'source_snapshot':sources,'no_new_numeric_acceptance':True,'no_experiment_modified':True,
  'no_history_deleted':True,'new_raw_data_copy_bytes':0,
  'limits':['Existing receipt identities are confirmed; this is not a rerun of their numerical computations.',
    'Source-only reads, live counters and input admission are not complete numerical qualification.',
    'Factor row requirements differ by cohort; do not substitute229212,223355 or225177 across cohorts.']}
 dest=HERE/'verified-evidence-and-scoped-coverage.json'
 with dest.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['checks','source_snapshot']},ensure_ascii=False))
 if not result['all_selected_receipt_SHA_passed']:
  print(json.dumps([r for r in checks if not r['passed']],ensure_ascii=False));raise SystemExit(1)
if __name__=='__main__':main()
