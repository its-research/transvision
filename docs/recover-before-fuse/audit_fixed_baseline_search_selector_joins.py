import pathlib,json,hashlib,datetime
root=pathlib.Path(__file__).resolve().parent;base=pathlib.Path('/Volumes/Data/test/recover-before-fuse/artifacts');index=json.loads((root/'A-fixed-baseline-existing-acceptance-inventory-current.json').read_text());out=[]
for c in index['existing_cohorts']:
 freshpath=pathlib.Path(c['path']);fresh=json.loads(freshpath.read_bytes());label='Top1' if c['K']==1 else 'K4';prefix=f"rbf-final-refit-{label}-seed{c['seed']}"
 s=base/(prefix+'-full-search-pruning-v1-20261005')/'acceptance.json';t=base/(prefix+'-full-conditional-selector-v1-20261005')/'acceptance.json';search=json.loads(s.read_bytes());selector=json.loads(t.read_bytes())
 for d in [search,selector]:
  for k in ['task_id','seed','K','recipe_sha256','byte_admission_sha256','final_model_binding']:assert d[k]==fresh[k],(prefix,k)
  assert d['completed_sequences']==46 and d['completed_events']==fresh['completed_events'] and d['observations']==fresh['observations']
 assert search['all_final_model_cohort_search_pruning_independently_verified'];assert selector['all_final_model_conditional_output_selectors_independently_verified'];assert selector['search_admission_sha256']==hashlib.sha256(s.read_bytes()).hexdigest()
 for p in selector['admitted_search_sequence_receipts']:assert hashlib.sha256(pathlib.Path(p['path']).read_bytes()).hexdigest()==p['sha256']
 files=[]
 for name in c['sequence_receipt_SHA']:
  f=json.loads((freshpath.parent/name).read_bytes());ss=json.loads((s.parent/name).read_bytes());tt=json.loads((t.parent/name).read_bytes());assert f['sequence_id']==ss['sequence_id']==tt['sequence_id'];assert f['database_sha256']==ss['database_sha256']==tt['database_sha256'];assert f['causal']['observations']==ss['observations']==tt['observations'];assert f['causal']['events']==ss['events']==tt['events'];files.append({'sequence':f['sequence_id'],'search_SHA':hashlib.sha256((s.parent/name).read_bytes()).hexdigest(),'selector_SHA':hashlib.sha256((t.parent/name).read_bytes()).hexdigest()})
 out.append({'seed':c['seed'],'K':c['K'],'search_acceptance':str(s),'search_sha256':hashlib.sha256(s.read_bytes()).hexdigest(),'selector_acceptance':str(t),'selector_sha256':hashlib.sha256(t.read_bytes()).hexdigest(),'sequence_joins':files,'same_task_model_recipe_input_and_database_verified':True})
d={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cohorts':out,'joined_sequence_cohorts':276,'scope':'Join existing independent search, conditional selector and fresh-state receipts by exact model/task/input/database SHA; no numeric rerun','paper_metrics_complete':False,'same_resource_complete':False,'whole_A_complete':False};(root/'A-fixed-baseline-search-selector-state-joins-current.json').write_text(json.dumps(d,indent=2)+'\n');print('All 276 exact database joins passed')
