"""Reuse original13 complete-cohort metric scalars; no metric engines or models run."""
import datetime,hashlib,json,math,statistics
from pathlib import Path
P=Path(__file__).resolve().parent;D=P.parent;B=Path('/Volumes/Data/test/recover-before-fuse');S=B/'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z';M=S/'metric-original-readback-v2'
REVALIDATION=D/'stage1-existing-metrics-revalidation-20261021T202651.json';REVALIDATION_SHA='81fa04a17056ede1637136a7390979cd1d59c8c0b17612c6f7fd7da0e8c5b998'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 assert sha(REVALIDATION)==REVALIDATION_SHA;old=json.loads(REVALIDATION.read_bytes());assert old['existing_13_config_metrics_revalidated'] and old['strict_M3_seed2027_still_failed'] and not old['M3_qualified_statistical_inference']
 receipt=M/'byte-readback-receipt.json';readback=json.loads(receipt.read_bytes());manifest=M/'original-byte-manifest.json';assert sha(manifest)==readback['manifest_sha256'];inventory=json.loads(manifest.read_bytes());meta=json.loads((S/'inputs.json').read_bytes())['original_metadata'];cohorts={x['run_id']:x for x in old['cohorts']};assert len(cohorts)==13
 bound=[]
 def original_file(rel):
  f=M/rel;rec=inventory[rel];assert sha(f)==rec['sha256'] and f.stat().st_size==rec['bytes'];bound.append({'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)});return json.loads(f.read_bytes())
 protocol=None;rows=[]
 for run,c in cohorts.items():
  method=run[:2];seed=None if method=='M1' else int(run.rsplit('-',1)[1]);area='birth' if method=='M4' else 'mechanism';rel=f'{area}/{run}'
  report=original_file(rel+'/report.json');metrics=original_file(rel+'/metrics.json');original_file(rel+'/runtime.json');assert report['files']['metrics.json']['sha256']==inventory[rel+'/metrics.json']['sha256']
  if protocol is None:protocol=report['protocol']
  else:assert report['protocol']==protocol
  assert report['coverage']['frames']==3316 and report['coverage']['sequences']==21 and report['reporting_scope']=='car_only'
  sr=S/f'streams/{area}/first/{run}/receipt.json';mr=meta[f'{area}/first/{run}/receipt.json'];assert sha(sr)==mr['sha256'];stream=json.loads(sr.read_bytes());assert stream['predictions_sha256']==report['predictions_sha256']==report['input_sources']['predictions']['sha256'];bound.append({'path':str(sr),'bytes':sr.stat().st_size,'sha256':sha(sr)})
  engine=Path(c['metric_receipt']);rec=old['files_read_back'][str(engine)];assert sha(engine)==rec['sha256'] and engine.stat().st_size==rec['bytes'];e=json.loads(engine.read_bytes());assert e['run_id']==run and e['actual_metric_engines_executed'] and e['all_original_full_sequence_and_cohort_metrics_independently_reproduced'] and e['full_native_frames']==3316 and e['strict_replay_pass']==c['strict_replay_pass'];bound.append({'path':str(engine),'bytes':engine.stat().st_size,'sha256':sha(engine)})
  a=report['primary_car']['trackeval'];n=report['primary_car']['nuscenes'];assert a==metrics['trackeval']['car']['summary'];assert all(n[k]==metrics['nuscenes'][k] for k in n)
  values={k:a[k] for k in ['HOTA','AssA','DetA','IDF1']};values.update(AMOTA=n['amota'],AMOTP_m=n['amotp'],nusc_FP=n['fp'],nusc_FN=n['fn'],nusc_IDS=n['ids'],nusc_Frag=n['frag']);assert all(type(x) in (int,float) and math.isfinite(x) for x in values.values())
  for k in ['HOTA','AssA','DetA','IDF1','AMOTA']:assert 0<=values[k]<=1
  rows.append({'run_id':run,'method':method,'seed':seed,'seed_interpretation':'deterministic forced all-unmatched; loaded1337 is not an additional random run' if method=='M1' else 'original frozen model seed','sequences':21,'frames':3316,'values_original_raw_units':values,'original_report_sha256':inventory[rel+'/report.json']['sha256'],'original_prediction_stream_sha256':report['predictions_sha256'],'independent_engine_receipt_sha256':rec['sha256'],'independent_metric_max_abs_difference':e['max_absolute_metric_difference'],'strict_replay_pass':c['strict_replay_pass'],'historical_descriptive_only':run=='M3-seed-2027','full_method_or_paper_accepted':False})
 assert len(rows)==13 and {r['run_id'] for r in rows}==set(cohorts)
 summaries=[]
 for method in ['M0','M1','M2','M3','M4']:
  group=[r for r in rows if r['method']==method];assert len(group)==(1 if method=='M1' else 3)
  metrics={key:{'mean':statistics.fmean(r['values_original_raw_units'][key] for r in group),'sample_standard_deviation':statistics.stdev(r['values_original_raw_units'][key] for r in group) if len(group)>1 else None} for key in group[0]['values_original_raw_units']}
  summaries.append({'method':method,'runs':len(group),'seeds':[r['seed'] for r in group],'metrics_descriptive_only':metrics,'sample_SD_denominator':'n-1' if len(group)>1 else None,'sample_SD_undefined_single_deterministic_run':method=='M1','all_included_runs_strict_replay_pass':all(r['strict_replay_pass'] for r in group),'eligible_for_M3_qualified_paired_inference':False if method=='M3' else None,'descriptive_summary_not_a_bootstrap_interval':True,'SPD_seen_val_exploratory':True,'full_method_comparison_accepted':False})
 assert all(x['sample_standard_deviation'] is None for x in next(r for r in summaries if r['method']=='M1')['metrics_descriptive_only'].values())
 units={key:{'unit':'raw fraction','higher_is_better':True,'display_percent_conversion_applied':False} for key in ['HOTA','AssA','DetA','IDF1','AMOTA']};units['AMOTP_m']={'unit':'meters','higher_is_better':False,'engine':'nuScenes center-distance adapter','V2V_native_AMOTP_fraction':False}
 for key in ['nusc_FP','nusc_FN','nusc_IDS','nusc_Frag']:units[key]={'unit':'count at standard nuScenes maximum-MOTA recall threshold','higher_is_better':False,'not_TrackEval_thresholdless_output_count':True}
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'source_revalidation_sha256':REVALIDATION_SHA,'dataset_scope':'SPD official_validation seen/exploratory; car only; complete21sequences3316frames per run','protocol':protocol,'metric_definitions':units,'rows':rows,'method_descriptive_summaries':summaries,'source_file_readback':bound,'excluded_time_metrics':{'TID':'original engine hardcodes0.5s period; not valid SPD seconds','LGD':'original engine hardcodes0.5s period; not valid SPD seconds'},'M3_seed2027_strict_failure_preserved':True,'M3_qualified_statistical_inference':False,'confidence_intervals_recomputed':False,'metric_engines_rerun':False,'models_or_trackers_rerun':False,'sequence_aggregates_replaced_with_sequence_arithmetic_mean':False,'full_E_accepted':False,'full_K_accepted':False,'full_A_K_complete':False,'publication_performed':False}
 out=P/'stage1-thirteen-config-bound-component-table.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'rows':len(rows),'method_summaries':len(summaries),'M1_sample_SD':None,'M3_qualified_inference':False,'AMOTP_unit':'meters, lower better','source_files_full_SHA_readback':len(bound),'path':str(out),'full_K_complete':False}))
if __name__=='__main__':main()
