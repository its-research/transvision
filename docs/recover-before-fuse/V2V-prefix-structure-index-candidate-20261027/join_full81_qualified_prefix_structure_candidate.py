"""Join complete V2V persistent reports; never substitutes for metrics or A-K.
Input index: {cases:[{seed,sequence_id,delay_us,database:{path,sha256},
raw:{path,sha256},factors:{path,sha256},structure:{path,sha256},
causal:{path,sha256},fresh_state:{path,sha256},conditional_action_search:{path,sha256}}]}.
All files must be original read-back bytes, and every expected case is required.
"""
import argparse, hashlib, importlib.util, json, pathlib, sqlite3, sys
P=pathlib.Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
COLLECTION=P/'full81-collected-20261024T0134'
RECEIPT='e89fe94e7e40fb211818ecdfdb959420ccfb3bc36e634131213ed9b4ea22fcbc'
JOIN='13152aaeafec80933be1f9be29961928ff93da8995953122da3aebc5ae09d96e'
INDEX='d568d61454c5458be98273ae3a82003782cc6cbd4fbbb3b33eb5e2034d5f84d3'
ADAPTER='1b93bb3953e8c62b2c1ce7b64d22a0cf3d45c4b5717f0481cbe8b6af05d2a3af'
FACTOR_ENTRY='ad77ff23fc27489279a4f65f165374c16057999a02b3d82b38793aac7500c66e'
SEMANTIC_ENTRY='1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f'
KINDS=('structure','causal','fresh_state','conditional_action_search')
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def read(rec):
 p=pathlib.Path(rec['path']);assert p.is_absolute() and sha(p)==rec['sha256']
 return json.loads(p.read_bytes())
def key(r):return r['seed'],r['sequence_id'],r['delay_us']
def require_coverage(cases,expected):
 keys=[key(c) for c in cases]
 assert len(keys)==81 and len(set(keys))==81, 'require 81 distinct complete cases'
 assert set(keys)==set(expected), 'case coverage differs from original full81'

QUALIFIED_ENTRY=pathlib.Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/V2V-fresh-state-query-cache-candidate-20261027/qualified_query_cache_entry.py')
QUALIFIED_ENTRY_SHA='278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912'
QUALIFICATION_SHA='a5de6c5a062f2692ea17642107add9bdfa9678e48496436bab5087a8de9d57a7'
def require_existing_semantic_entry(kind,binding):
 if binding['entry_sha256']==SEMANTIC_ENTRY:return
 assert kind=='fresh_state' and binding['entry_sha256']==QUALIFIED_ENTRY_SHA
 assert sha(QUALIFIED_ENTRY)==QUALIFIED_ENTRY_SHA
 assert binding['original_source_sha256']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 assert binding['qualified_candidate_sha256']=='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
 assert binding['qualification_readback_sha256']==QUALIFICATION_SHA
 assert binding['NumPy']=='1.26.4' and len(binding['BLAS'])==1
 pool=binding['BLAS'][0];assert pool['sha256']=='dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7' and pool['RTLD_NOLOAD'] is True
 assert pool['interfaces'] and all(row['threads']==1 for row in pool['interfaces'])
 assert binding['original_checker_replaced'] is False and binding['automatic_retry'] is False

STRUCTURE_ENTRY=pathlib.Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/V2V-prefix-structure-index-candidate-20261027/qualified_prefix_structure_entry.py')
STRUCTURE_ENTRY_SHA='d8b1154c9e9b9b4dc64ec37f6e1d706f06014915de6c5dcb360c2d1feb9a2777'
STRUCTURE_CANDIDATE_SHA='43c3d1cbd828931ccd4e6ca48bda91d262299ed0e4ad0fc45d3d8ff3d4e34636'
STRUCTURE_PROOF_SHA='fa791248bc2990275139f7853efb98bfd5d7a6fe65e5bb752a8e3ffd5eb04853'
def require_semantic_entry(kind,binding):
 if binding['entry_sha256']!=STRUCTURE_ENTRY_SHA:
  return require_existing_semantic_entry(kind,binding)
 assert kind=='fresh_state' and binding['kind']=='fresh_state'
 assert sha(STRUCTURE_ENTRY)==STRUCTURE_ENTRY_SHA
 assert binding['original_source_sha256']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 assert binding['qualified_candidate_sha256']==STRUCTURE_CANDIDATE_SHA
 assert binding['qualification_readback_sha256']==STRUCTURE_PROOF_SHA
 assert binding['NumPy']=='1.26.4' and len(binding['BLAS'])==1
 pool=binding['BLAS'][0]
 assert pool['sha256']=='dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7' and pool['RTLD_NOLOAD'] is True
 assert pool['interfaces'] and all(row['threads']==1 for row in pool['interfaces'])
 assert binding['original_checker_replaced'] is False and binding['automatic_retry'] is False

def require_complete_qualification():
 assert sha(QUALIFIED_ENTRY)==QUALIFIED_ENTRY_SHA
 spec=importlib.util.spec_from_file_location('qualified_join_control',QUALIFIED_ENTRY);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.validate_qualification()

 assert sha(STRUCTURE_ENTRY)==STRUCTURE_ENTRY_SHA
 spec=importlib.util.spec_from_file_location('structure_qualified_join_control',STRUCTURE_ENTRY);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.validate_qualification()

def join(index_path,index_sha):
 require_complete_qualification()
 candidate=P/'v2v_database_admission_configuration_fix_candidate.py';assert sha(candidate)==ADAPTER
 spec=importlib.util.spec_from_file_location('v2v_join_admission',candidate);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 accepted,_=module.require_complete_collection(COLLECTION,RECEIPT,JOIN,INDEX)
 expected={key(read(r)):(read(r),r) for r in accepted['reports']}
 idx=read(dict(path=str(index_path),sha256=index_sha));require_coverage(idx['cases'],expected)
 manifest=P/'persistent-oracle-bindings-20261024/manifest.json';manifest_sha=sha(manifest)
 assert manifest_sha=='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b', 'original semantic manifest changed'
 for record in json.loads(manifest.read_bytes())['sources'].values():assert sha(record['path'])==record['sha256']
 assert sha(P/'verify_persistent_factors_configuration_fix_candidate.py')==FACTOR_ENTRY
 assert sha(P/'run_frozen_semantic_check.py')==SEMANTIC_ENTRY
 totals=dict(cases=0,events=0,rows=0,potential_entries=0);seen_databases=set();results=[]
 for case in idx['cases']:
  source,srec=expected[key(case)];dbrec=case['database'];dbpath=pathlib.Path(dbrec['path']);dbsha=dbrec['sha256']
  assert dbpath.is_absolute() and sha(dbpath)==dbsha and dbsha not in seen_databases
  seen_databases.add(dbsha)
  with sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True) as db:
   db.execute('PRAGMA query_only=ON')
   counts={table:db.execute('SELECT count(*) FROM '+table).fetchone()[0] for table in ('events','observations','potentials')}
   sequence=json.loads(db.execute("SELECT v FROM meta WHERE k='sequence_id'").fetchone()[0])
  assert sequence==case['sequence_id'] and counts['events']==source['events'] and counts['observations']==source['rows']
  raw=read(case['raw']);factor=read(case['factors'])
  assert key(raw)==key(factor)==key(case)
  for r in (raw,factor):assert r['database_sha256']==dbsha and r['rows']==source['rows'] and r['checkpoint_sha256']==source['checkpoint_sha256']
  assert raw['complete_original_sequence'] is True and raw['independent_database_numeric_loop_unchanged'] is True
  assert raw['admission_adapter_sha256']==ADAPTER and raw['raw_context_full81_join_sha256']==JOIN
  assert raw['events']==raw['original_sequence_events']==source['events']
  assert raw['atol']==raw['rtol']==1e-8
  assert raw['all_203_features_and_world_state_values_bound_to_raw_cache'] is True
  assert raw['all_contexts_bound_to_exact_first_arrival_history'] is True
  assert factor['entry_sha256']==FACTOR_ENTRY and factor['collection_receipt_sha256']==RECEIPT and factor['full81_join_sha256']==JOIN
  assert factor['raw_report_sha256']==case['raw']['sha256'] and factor['source_report_sha256']==srec['sha256']
  assert factor['independent_logits_and_factors_recomputed'] is True and factor['atol']==factor['rtol']==1e-4
  assert factor['potential_entries']==counts['potentials']
  for kind in KINDS:
   report=read(case[kind]);binding=report['binding'];r=report['result']
   assert binding['kind']==kind and binding['manifest_sha256']==manifest_sha
   require_semantic_entry(kind,binding)
   assert binding['database_sha256']==dbsha and pathlib.Path(binding['database']).resolve()==dbpath.resolve()
   assert binding['automatic_retry'] is False
   assert not r.get('import_check_only',False) and r['events']==source['events']
   if kind!='causal':assert r['database_sha256']==dbsha and r['atol']==r['rtol']==1e-8
   if kind=='structure':
    assert r['sequence_id']==sequence and r['strict_explicit_residual_partition_pass'] is True and r['declared_fixed_support_coverage_pass'] is True
    assert r['all_padded_mass_arithmetic_independently_verified'] is True
   elif kind=='causal':
    assert r['observations']==source['rows'] and r['raw_observation_bytes_and_scalar_columns_verified'] is True
    assert r['all_cumulative_raw_factor_commit_digests_verified'] is True and r['all_admitted_information_and_arrivals_before_decision'] is True and r['no_old_factor_rescore'] is True
   elif kind=='fresh_state':assert r['sequence']==sequence and r['stored_states_and_chosen_outputs_checked'] is True
   else:
    for field in ('all_selected_actions_raw_support_legal','bounded_search_gap_and_shared_budget_verified','action_domain_not_restricted_to_retained_posterior','own_selected_state_export_verified'):assert r[field] is True
    assert r['capacity_undecided_counted_as_optimal'] is False
  assert sha(dbpath)==dbsha
  totals['cases']+=1;totals['events']+=source['events'];totals['rows']+=source['rows'];totals['potential_entries']+=counts['potentials']
  results.append(dict(seed=case['seed'],sequence_id=sequence,delay_us=case['delay_us'],database_sha256=dbsha,reports={name:case[name] for name in ('raw','factors')+KINDS}))
 assert totals['events']==17937 and totals['rows']==2084455
 return dict(**totals,raw_collection_join_sha256=JOIN,report_index_sha256=index_sha,entry_sha256=sha(__file__),all_full81_persistent_reports_joined=True,semantic_atol=1e-8,semantic_rtol=1e-8,factor_atol=1e-4,factor_rtol=1e-4,reports=results,independent_metrics_complete=False,same_resource_comparisons_complete=False,A_K_complete=False)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--index',type=pathlib.Path,required=True);parser.add_argument('--index-sha256',required=True);parser.add_argument('--output',type=pathlib.Path,required=True);a=parser.parse_args();assert not sys.flags.optimize and not a.output.exists()
 result=join(a.index,a.index_sha256)
 with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
