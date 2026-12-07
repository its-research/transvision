"""Joint unmatched-count bookkeeping over fixed235 conditional interventions."""
from pathlib import Path
from collections import Counter
import datetime,json,hashlib
B=Path('/Volumes/Data/test/recover-before-fuse')
ROOT=B/'seed3407-frozen-ROI235-conditional-diagnostics-20261025'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def partition(result):
 pairs=result['matches'];pred={r['prediction_id'] for r in pairs};gt={r['GT_id'] for r in pairs}
 up,ug=result['unmatched_predictions'],result['unmatched_GT']
 assert len(pred)==len(gt)==result['matched_pairs']==len(pairs)
 assert len(set(up))==len(up) and len(set(ug))==len(ug)
 assert not pred.intersection(up) and not gt.intersection(ug)
 assert len(pred)+len(up)==result['ROI_prediction_count']
 assert len(gt)+len(ug)==result['ROI_GT_count']
 return len(up),len(ug),pred|set(up)
def main():
 assert not __import__('sys').flags.optimize
 summary_path=ROOT/'run-1/complete-conditional-diagnostic-summary.json';assert sha(summary_path)=='e6c1e0cdf298f8ec60068d4e8b494fd1b5ef70e024ebfb56619d2e23187454d2'
 review=ROOT/'complete-artifact-and-scope-review.json';assert sha(review)=='7cc9e134314bb1a6e0bfd96d35800e209d235b000da4c55ccedd6dd4fe3d4898'
 summary=json.loads(summary_path.read_bytes());assert summary['seed']==3407 and summary['complete'] and len(summary['case_artifacts'])==235
 rows=[]
 for artifact in summary['case_artifacts']:
  assert sha(artifact['path'])==artifact['sha256'];case=json.loads(Path(artifact['path']).read_bytes());selected,control=case['selected'],case['control']
  sp,sg,si=partition(selected);cp,cg,ci=partition(control)
  assert selected['ROI_GT_count']==control['ROI_GT_count']
  dp,dg,dm=sp-cp,sg-cg,selected['matched_pairs']-control['matched_pairs'];assert dg==-dm
  assert selected['ROI_prediction_count']-control['ROI_prediction_count']==dp+dm
  if dp==dg==0:category='unchanged_unmatched_counts'
  elif dp<=0 and dg<=0:category='both_nonincreasing_at_least_one_decreases'
  elif dp>=0 and dg>=0:category='both_nondecreasing_at_least_one_increases'
  else:assert dp*dg<0;category='opposing_unmatched_count_changes'
  smap={x['GT_id']:x['prediction_id'] for x in selected['matches']};cmap={x['GT_id']:x['prediction_id'] for x in control['matches']}
  rows.append(dict(sequence=artifact['sequence'],event=artifact['event_ordinal'],component=artifact['component'],case_sha256=artifact['sha256'],selected_predictions=selected['ROI_prediction_count'],control_predictions=control['ROI_prediction_count'],GT_count=selected['ROI_GT_count'],selected_matches=selected['matched_pairs'],control_matches=control['matched_pairs'],selected_unmatched_predictions=sp,control_unmatched_predictions=cp,selected_unmatched_GT=sg,control_unmatched_GT=cg,delta_unmatched_predictions=dp,delta_unmatched_GT=dg,delta_matches=dm,category=category,selected_only_ROI_output_ids=sorted(si-ci),control_only_ROI_output_ids=sorted(ci-si),same_GT_different_current_output_identifier=[dict(GT_id=g,selected_prediction=smap[g],control_prediction=cmap[g]) for g in sorted(set(smap)&set(cmap)) if smap[g]!=cmap[g]]))
 counts=dict(Counter(r['category'] for r in rows));strata={k:dict(Counter(r['category'] for r in rows if ('more' if r['delta_matches']>0 else 'fewer' if r['delta_matches']<0 else 'equal')==k)) for k in ['more','fewer','equal']}
 assert sum(counts.values())==235
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),program_sha256=sha(Path(__file__)),source_summary_sha256=sha(summary_path),source_scope_review_sha256=sha(review),candidates=235,unique_sequence_events=len({(r['sequence'],r['event']) for r in rows}),candidate_component_units_not_independent_frames=True,category_counts=counts,category_counts_by_match_count_change=strata,output_identity_sets_differ=sum(bool(r['selected_only_ROI_output_ids'] or r['control_only_ROI_output_ids']) for r in rows),same_GT_different_output_identifier_cases=sum(bool(r['same_GT_different_current_output_identifier']) for r in rows),rows=rows,no_summed_FP_FN_or_official_metrics=True,interpretation='Single-frame geometric bookkeeping anchored to saved actual histories. Distinguish unmatched-prediction versus unmatched-GT changes; do not equate match-count reduction alone with overall quality loss.',scope_limitations=['No native FP/FN/IDS/HOTA acceptance or temporal counterfactual replay.','Current output identifier substitutions are geometric assignment diagnostics, not proven physical identity switches.','Overlapping candidate-component interventions must not be summed as an executed prediction stream or independent sample.','Input publisher release identity and full protocol qualification remain separate.'],recovery_advantage_proven=False,full_F_accepted=False,full_A_K_accepted=False,teacher_modified=False)
 out=ROOT/'joint-unmatched-count-diagnostic.json'
 with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
if __name__=='__main__':main()
