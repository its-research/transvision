"""Reuse four SHA-bound original checks; run remaining two in separate processes once. Never signal existing work."""
import argparse, datetime, hashlib, importlib.util, json, os, re, shutil, socket, sqlite3, subprocess, sys, time, traceback
from pathlib import Path
P=Path(__file__).resolve().parent
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
O=V/'ubuntu26-full-replay-20261025';F=O/'remaining80-first-wave-20261026';D=F/'unit3-collected-final-20261027'
OUT=P/'unit3-qualified-remaining-once'
DB=D/'complete-unit-0003/replay/sequence-0.sqlite';DB_SHA='1e7d2e801eea9f68bf5f6edf6f127c765f2a563dc669a81c21e093be14c9f835'
RECEIPT=F/'unit3-four-checks-readback-20261027.json';RECEIPT_SHA='706b7164f7da3aaa082ff2e779c6c78431d2920518aeab3ed7ed229e027153b7'
ENTRY=P/'qualified_query_cache_entry.py';ENTRY_SHA='278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def validate_inputs():
 assert not sys.flags.optimize
 assert sha(ENTRY)==ENTRY_SHA
 q=load('qualified_entry_validation',ENTRY);q.validate_qualification()
 driver=O/'verify_collected_case_provenance_fix_candidate.py';assert sha(driver)=='99336fea75795b30cb0d1fb2195cc18c67723c34bd3905f3eabe171fd97fb885'
 m=load('original_case_binding',driver);m.require_frozen_inputs();unit,ck,source,binding,case=m.select_case(3)
 assert (unit['seed'],unit['events'],unit['expected_original_factor_rows'])==(1337,198,25344)
 collection=D/'collection-receipt.json';assert sha(collection)=='3e16f6ad173653405ac877cbb0140e8d0a53ba7da09ac4020bea4875ee753a56'
 c=json.loads(collection.read_bytes());assert c['status']=='completed' and c['all_registered_artifacts_full_SHA'] and c['all_replay_members_full_SHA']
 for row in c['artifacts'].values():assert Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256']
 seal_path=D/'complete-unit-seal.json';assert sha(seal_path)=='a9ff96b9a41a1b64d9d9603e1b1abb39a72d5011678bc8e2868ca93b6e3fadff'
 seal=json.loads(seal_path.read_bytes());assert (seal['seed'],seal['sequence_id'],seal['delay_us'],seal['events'])==(unit['seed'],unit['sequence_id'],unit['delay_us'],unit['events'])
 for name,row in seal['files'].items():
  path=DB.parent/name;assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
 assert sha(DB)==DB_SHA
 assert sha(RECEIPT)==RECEIPT_SHA
 r=json.loads(RECEIPT.read_bytes());reports=r['completed_original_checks'];assert set(reports)=={'raw','factors','structure','causal'}
 data={}
 for kind,row in reports.items():
  path=Path(row['path']);assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'];data[kind]=json.loads(path.read_bytes())
 raw=data['raw'];factor=data['factors']
 assert (raw['seed'],raw['sequence_id'],raw['delay_us'],raw['events'],raw['rows'])==(unit['seed'],unit['sequence_id'],unit['delay_us'],198,25344)
 assert raw['database_sha256']==DB_SHA and raw['atol']==raw['rtol']==1e-8 and raw['complete_original_sequence']
 assert raw['all_203_features_and_world_state_values_bound_to_raw_cache'] and raw['all_contexts_bound_to_exact_first_arrival_history']
 assert raw['admission_adapter_sha256']==m.FROZEN_INPUTS['v2v_database_admission_configuration_fix_candidate.py']
 assert factor['database_sha256']==DB_SHA and factor['raw_report_sha256']==reports['raw']['sha256'] and factor['source_report_sha256']==source['sha256']
 assert factor['rows']==25344 and factor['atol']==factor['rtol']==1e-4 and factor['independent_logits_and_factors_recomputed']
 assert factor['checkpoint_sha256']==unit['checkpoint_sha256'] and factor['weights_sha256']==sha(ck.parent/'weights.pt')
 assert factor['entry_sha256']==m.FROZEN_INPUTS['verify_persistent_factors_configuration_fix_candidate.py']
 for kind in ('structure','causal'):
  b=data[kind]['binding'];assert b['kind']==kind and b['database_sha256']==DB_SHA and b['manifest_sha256']==q.MANIFEST_SHA and b['entry_sha256']==m.FROZEN_INPUTS['run_frozen_semantic_check.py']
  assert data[kind]['result']['events']==198
 assert data['structure']['result']['strict_explicit_residual_partition_pass'] and data['structure']['result']['declared_fixed_support_coverage_pass']
 for key in ('raw_observation_bytes_and_scalar_columns_verified','all_cumulative_raw_factor_commit_digests_verified','all_admitted_information_and_arrivals_before_decision','no_old_factor_rescore'):assert data['causal']['result'][key]
 db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 try:
  ids=[row[0] for row in db.execute('SELECT component FROM component_catalog ORDER BY component')];assert len(ids)==317 and all(type(c) is int and c>0 for c in ids)
  state_count=sum(db.execute(f'SELECT count(*) FROM pc{c}_states').fetchone()[0] for c in ids)
  events=predictions=0
  for raw_prediction, in db.execute('SELECT prediction FROM events ORDER BY ordinal'):
   events+=1;predictions+=len(json.loads(raw_prediction)['predictions'])
 finally:db.close()
 assert state_count==445762 and events==198 and predictions>0
 return {'unit':unit,'reports':reports,'states':state_count,'events':events,'predictions':predictions,'database_sha256':DB_SHA,'qualification_readback_sha256':q.PROOF_SHA,'qualified_entry_sha256':ENTRY_SHA,'original_manifest_sha256':q.MANIFEST_SHA}
def sample():
 v=subprocess.check_output(['/usr/bin/vm_stat'],text=True);m=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);s=subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage'],text=True)
 return {'at':datetime.datetime.now().astimezone().isoformat(),'memory_free_percentage':int(re.search(r'free percentage:\s*(\d+)%',m).group(1)),'swapouts':int(re.search(r'Swapouts:\s*(\d+)',v).group(1)),'swap_used_bytes':int(float(re.search(r'used\s*=\s*([\d.]+)M',s).group(1))*1024**2),'disk_free_bytes':shutil.disk_usage(P).free}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true');a=ap.parse_args();binding=validate_inputs()
 if not a.execute:print(json.dumps({'preflight_passed':True,'states':binding['states'],'events':binding['events'],'predictions':binding['predictions'],'four_original_reports_reusable':True,'numeric_execution':False}));return
 assert not OUT.exists(),'exclusive once-only output already exists'
 # Avoid starting a redundant state replay if the original has completed while preparing.
 if (D/'independent/fresh_state/result.json').exists():print(json.dumps({'executed':False,'reason':'original state report appeared; collect original completion instead'}));return
 before=sample();time.sleep(30);after=sample()
 admitted=min(before['memory_free_percentage'],after['memory_free_percentage'])>=40 and after['swapouts']==before['swapouts'] and after['swap_used_bytes']-before['swap_used_bytes']<=1048576 and after['disk_free_bytes']>=2*1024**3
 if not admitted:print(json.dumps({'executed':False,'admitted':False,'before':before,'after':after}));return
 OUT.mkdir(exist_ok=False)
 binding.update({'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'pid':os.getpid(),'host':socket.gethostname(),'resource_admission':{'before':before,'after':after,'single_BLAS_thread_per_new_process':True},'original_live_checker_signalled_or_replaced':False,'teacher_modified':False,'automatic_retry':False})
 (OUT/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
 try:
  for kind,args in [('fresh_state',[ENTRY,'--database',DB,'--database-sha256',DB_SHA,'--output',OUT/'fresh_state']),('conditional_action_search',[V/'run_frozen_semantic_check.py','--kind','conditional_action_search','--manifest-sha256',binding['original_manifest_sha256'],'--database',DB,'--database-sha256',DB_SHA,'--output',OUT/'conditional_action_search'])]:
   assert sha(ENTRY)==ENTRY_SHA
   with (OUT/(kind+'.log')).open('x') as log:
    child=subprocess.Popen([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,env=env)
    (OUT/(kind+'-started.json')).write_text(json.dumps({'pid':child.pid,'at':datetime.datetime.now().astimezone().isoformat(),'database_sha256':DB_SHA,'automatic_retry':False},indent=2)+'\n')
    code=child.wait();assert code==0,(kind,code)
   print(json.dumps({'phase':kind,'completed':True}),flush=True)
  fresh=json.loads((OUT/'fresh_state/result.json').read_bytes());action=json.loads((OUT/'conditional_action_search/result.json').read_bytes())
  assert (fresh['result']['states'],fresh['result']['events'],fresh['result']['predictions'])==(binding['states'],198,binding['predictions'])
  assert fresh['result']['atol']==fresh['result']['rtol']==action['result']['atol']==action['result']['rtol']==1e-8
  assert action['result']['events']==198 and action['result']['database_sha256']==DB_SHA and action['result']['all_selected_actions_raw_support_legal'] and action['result']['bounded_search_gap_and_shared_budget_verified']
  validate_inputs()
  reports=dict(binding['reports'])
  for kind in ('fresh_state','conditional_action_search'):
   path=OUT/kind/'result.json';reports[kind]={'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
  summary={'unit_index':3,'seed':binding['unit']['seed'],'sequence_id':binding['unit']['sequence_id'],'delay_us':binding['unit']['delay_us'],'events':198,'factor_rows':25344,'database':{'path':str(DB),'sha256':DB_SHA},'reports':reports,'six_checks_completed':True,'four_original_reports_reused':True,'fresh_state_qualified_query_cache':True,'qualification_readback_sha256':binding['qualification_readback_sha256'],'full81_accepted':False,'original_checker_signalled_or_replaced':False,'teacher_modified':False,'automatic_retry':False,'full_SHA_terminal_collector_pending':True}
  (OUT/'unit-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({'six_checks_completed':True,'terminal_readback_pending':True}),flush=True)
 except BaseException as e:
  (OUT/'failure.json').write_text(json.dumps({'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
