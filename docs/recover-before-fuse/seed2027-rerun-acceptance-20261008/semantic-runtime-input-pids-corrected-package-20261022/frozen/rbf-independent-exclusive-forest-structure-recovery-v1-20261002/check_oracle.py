"""New oracle software gate on existing sealed fixtures; no experiment rerun."""
from pathlib import Path
from decimal import Decimal,localcontext
import copy,json,math,sqlite3,time
from oracle import audit_database,IndependentRootTree,regions,sha,digest,canonical
from causal import verify_database
R=Path('/Volumes/Data/test/recover-before-fuse');D=Path(__file__).parent
O=R/'artifacts/rbf-independent-exclusive-forest-oracle-software-gate-v1-20261002'
def main():
 sources={name:sha(D/name) for name in ('oracle.py','causal.py','check_oracle.py')};results=[];started=time.monotonic()
 try:
  for role,directory in [('interface','rbf-exclusive-frontier-CPU-interface-v1-20261002'),('recovery','rbf-exclusive-frontier-causal-recovery-CPU-v1-20261002')]:
   b=R/'artifacts'/directory;matrix=json.loads((b/'interface-matrix.json').read_text());proof=json.loads((b/'acceptance.json').read_text());assert proof['task_id']==matrix['task_id']
   key='artifacts' if role=='interface' else 'registered_artifacts';assert sha(b/'interface-matrix.json')==proof[key]['interface-matrix']['sha256']
   for case in matrix['cases']:
    p=b/'unpack/case-databases'/case['database']['path'];v=audit_database(p,case['database']['sha256']);v['raw_factor_causal_binding']=verify_database(p,case['database']['sha256']);v['fixture_role']=role;results.append(v)
    done=len(results)
    if done%24==0:print(json.dumps(dict(stage='new_independent_exclusive_oracle_software_gate',completed_cases=done,total_cases=297,ETA_seconds=(time.monotonic()-started)*(297-done)/done)),flush=True)
   if role=='interface':interface_matrix=matrix;interface_base=b
  assert len(results)==297 and sum(r['events'] for r in results)==1548 and sum(r['output_class_recoveries_verified'] for r in results)==9
  case=next(c for c in interface_matrix['cases'] if any(s['residual_exclusion_references'] for snap in c['snapshots'] for s in snap['audit']['components']))
  db=sqlite3.connect(interface_base/'unpack/case-databases'/case['database']['path']);summary=next(s for snap in case['snapshots'] for s in snap['audit']['components'] if s['residual_exclusion_references']);c=summary['component']
  slots=list(db.execute(f'SELECT source,frame FROM pc{c}_observations ORDER BY i'));factors=[[] for x in slots]
  for i,p,w in db.execute(f'SELECT i,p,w FROM pc{c}_potentials ORDER BY i,p'):factors[i].append((p,w))
  tree=IndependentRootTree(db.execute(f'SELECT * FROM pc{c}_prefixes').fetchall(),slots,factors,'fixture');db.close();mutations=[]
  for kind in ('missing_exclusion','duplicate_exclusion','unsupported_active_sha','wrong_region_depth','lowered_residual_upper','incorrect_exclusion_mass'):
   s=copy.deepcopy(summary);row=next(r for r in s['frontier'] if r['excluded_leaves'])
   if kind=='missing_exclusion':row['excluded_leaves']=[]
   elif kind=='duplicate_exclusion':row['excluded_leaves'].append(copy.deepcopy(row['excluded_leaves'][0]))
   elif kind=='unsupported_active_sha':s['active'][0]['sha256']='0'*64
   elif kind=='wrong_region_depth':row['depth']+=1
   elif kind=='lowered_residual_upper':row['log_upper']-=1.
   elif kind=='incorrect_exclusion_mass':row['log_excluded_mass']+=1.
   row['region_sha256']=digest({k:v for k,v in row.items() if k!='region_sha256'});s['residual_region_metadata_bytes']=len(canonical(s['frontier']))
   try:regions(tree,s,case['width'])
   except AssertionError:mutations.append(kind)
   else:raise AssertionError('deliberate semantic corruption accepted: '+kind)
  # Stable independent reference must work at every allowed aggregate scale;
  # compare with float64 expm1 only as a software reference sanity check.
  scales=[]
  with localcontext() as ctx:
   ctx.prec=90
   for gross in (-1e8,1e8,-1e6,0.):
    for delta in (1e-5,.01,20.):
     lower=float(gross-delta);g=Decimal.from_float(gross);expected=float(g+(1-(Decimal.from_float(lower)-g).exp()).ln());comparison=gross+math.log(-math.expm1(lower-gross));assert abs(expected-comparison)<=1e-8+1e-8*abs(comparison);scales.append(dict(gross=gross,delta=delta,finite=math.isfinite(expected)))
  assert sources=={name:sha(D/name) for name in sources}
  receipt=dict(kind='rbf_new_exclusive_independent_oracle_software_gate_v2',sources=sources,completed_cases=297,completed_events=1548,independent_output_class_recoveries=9,causal_raw_factor_digest_checks=True,rejection_mutations=mutations,deep_log_mass_reference_cases=scales,max_abs_arithmetic_error=max(r['max_abs_arithmetic_error'] for r in results),atol=1e-8,rtol=1e-8,production_rerun=False,real_cohort_admitted=False,paper_performance_complete=False,elapsed_seconds=time.monotonic()-started)
  p=O/'software-gate-v2.json';assert not p.exists();p.write_text(json.dumps(receipt,indent=2)+'\n');(O/'software-gate-v2-results.json').write_text(json.dumps(results)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='deep_log_mass_reference_cases'}),flush=True)
 except Exception as e:
  p=O/'software-gate-v2-failure.json';assert not p.exists();p.write_text(json.dumps(dict(type=type(e).__name__,message=str(e),checked_cases=len(results),real_cohort_admitted=False),indent=2)+'\n');raise
if __name__=='__main__':main()
