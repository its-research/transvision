"""Reuse complete accepted component metrics and paired summaries; no new metric or bootstrap run."""
from pathlib import Path
import datetime,hashlib,json,statistics,collections
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';P=Path(__file__).resolve().parent
TABLE=D/'K-stage1-component-table-20261027/stage1-thirteen-config-bound-component-table.json'
RV=D/'stage1-mechanism-evidence-revalidation-20261021T202912.json'
ORIGINAL=B/'artifacts/rbf-stage1-full-paired-score-intervention-identification-20261007T100540604898Z/independent-complete-birth-only-counterfactual-and-observable-error-effect.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 table=json.loads(TABLE.read_bytes());rv=json.loads(RV.read_bytes());assert sha(RV)=='2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b';assert sha(ORIGINAL)==rv['files_read_back'][str(ORIGINAL)]['sha256'];original=json.loads(ORIGINAL.read_bytes())
 for row in table['source_file_readback']:assert sha(row['path'])==row['sha256'] and Path(row['path']).stat().st_size==row['bytes']
 assert table['dataset_scope'].startswith('SPD official_validation seen/exploratory')
 selected={(r['method'],r['seed']):r for r in table['rows'] if r['method'] in ['M0','M4']};assert len(selected)==6
 seeds=[1337,2027,3407];perseed=[];marginals=[]
 for seed in seeds:
  left,right=selected['M0',seed],selected['M4',seed]
  assert left['strict_replay_pass'] and right['strict_replay_pass'] and left['sequences']==right['sequences']==21 and left['frames']==right['frames']==3316
  assert set(left['values_original_raw_units'])==set(right['values_original_raw_units'])
  differences={k:right['values_original_raw_units'][k]-left['values_original_raw_units'][k] for k in left['values_original_raw_units']}
  perseed.append({'seed':seed,'M0_run':left['run_id'],'M4_run':right['run_id'],'sequences':21,'frames':3316,'M4_minus_M0_original_full_cohort_metrics':differences,'source_reports':{'M0':left['original_report_sha256'],'M4':right['original_report_sha256']},'newly_aggregated_sequence_metrics':False})
  effects=original['complete_paired_GT_observable_error_effects'][str(seed)];trans=effects['label_transitions_M0_to_M4'];assert sum(x['count'] for x in trans)==effects['complete_paired_GT_frame_observations']==26648
  labels={'correct','unknown','wrong_under_unique_global_ID_assignment'};l=collections.Counter();r=collections.Counter()
  for x in trans:assert x['M0'] in labels and x['M4'] in labels;l[x['M0']]+=x['count'];r[x['M4']]+=x['count']
  marginals.append({'seed':seed,'paired_GT_frame_observations':26648,'M0_labels':dict(l),'M4_labels':dict(r),'M4_minus_M0_label_counts':{k:r[k]-l[k] for k in sorted(labels)},'source_transitions':trans,'unknown_not_reclassified_as_wrong_or_FN':True})
 metrics=list(perseed[0]['M4_minus_M0_original_full_cohort_metrics']);summaries={}
 for metric in metrics:
  values=[x['M4_minus_M0_original_full_cohort_metrics'][metric] for x in perseed];direction=table['metric_definitions'][metric]
  summaries[metric]={'three_seed_mean_difference':statistics.mean(values),'three_seed_sample_SD_of_paired_differences':statistics.stdev(values),'definition':direction,'descriptive_seed_SD_not_confidence_interval':True}
 aliases={'AMOTA':'amota','AMOTP_m':'amotp','nusc_FP':'fp','nusc_FN':'fn','nusc_IDS':'ids','nusc_Frag':'frag'};intervals={}
 for name,key in aliases.items():
  value=original['M4_minus_M0_complete_10000_cluster_bootstrap_intervals'][key];assert value['available'] and value['total_replicates']==10000 and value['low']<=value['high'];intervals[name]={'original_interval':value,'contains_zero':value['low']<=0<=value['high'],'new_bootstrap_executed':False}
 mainmetrics=['HOTA','AssA','DetA','IDF1','AMOTA'];assert all(all(r['M4_minus_M0_original_full_cohort_metrics'][k]<0 for k in mainmetrics) for r in perseed)
 assert all(r['M4_minus_M0_original_full_cohort_metrics']['nusc_FN']>0 and r['M4_minus_M0_original_full_cohort_metrics']['nusc_FP']<0 for r in perseed)
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'source_table':{'path':str(TABLE),'sha256':sha(TABLE)},'source_original_paired_report':{'path':str(ORIGINAL),'sha256':sha(ORIGINAL)},'source_revalidation_sha256':sha(RV),'source_component_files_rehashed':len(table['source_file_readback']),'scope':'SPD seen/exploratory validation, original M0-vs-M4 residual-birth-score conditional intervention; not Recover-Before-Fuse learned recovery method comparison','per_seed_differences':perseed,'descriptive_three_seed_summary':summaries,'reused_original_sequence_cluster_bootstrap_intervals':intervals,'paired_geometric_global_identity_label_marginals':marginals,'all_three_seeds_HOTA_AssA_DetA_IDF1_AMOTA_lower':True,'all_three_seeds_nusc_FP_lower_FN_higher':True,'nusc_counts_are_original_each_run_max_MOTA_recall_threshold_counts_not_common_fixed_threshold_causal_counts':True,'SPD_AMOTP_units':'meters; lower is better; not native V2V AMOTP fraction','HOTA_AssA_DetA_IDF1_units':'raw fractions; changes here are not percentage point conversion','selection_or_protocol_changed':False,'models_metric_engines_or_bootstrap_rerun':False,'unknown_labels_equated_to_physical_identity_errors':False,'M3_included_in_qualified_inference':False,'physical_recovery_benefit_supported_by_this_contrast':False,'overall_RBF_advantage_or_disadvantage_proven':False,'full_E_G_K_or_paper_accepted':False,'full_A_K_complete':False}
 out=P/'M4-minus-M0-complete-cohort-quality-balance.json'
 with out.open('x') as f:f.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 assert json.loads(out.read_bytes())==result
 print(json.dumps({'mean_differences':{k:v['three_seed_mean_difference'] for k,v in summaries.items()},'all_seed_primary_metrics_lower':True,'paired_correct_count_changes':[x['M4_minus_M0_label_counts']['correct'] for x in marginals],'new_metric_or_bootstrap_execution':False,'full_A_K_complete':False}))
if __name__=='__main__':main()
