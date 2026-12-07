"""Final full SHA readback, requiring independently observed supervisor exit0."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,sys
P=Path(__file__).resolve().parent
COORDINATOR_SHA='bf8e37c946f636b4d4cfa7903f340c0ef1338a9ea0ccbb0745ff099314010783'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--collected',type=Path,required=True);ap.add_argument('--observed-supervisor-exit-code',type=int,required=True);a=ap.parse_args();assert not sys.flags.optimize and a.observed_supervisor_exit_code==0
 driver=P/'run_complete_unit4_six_checks.py';assert sha(driver)==COORDINATOR_SHA;m=load('actual_complete_unit4_check_coordinator',driver);original,u,ck,source,binding,case,q=m.source_preflight()
 D=a.collected.absolute();assert D.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(p.is_symlink() for p in (D,*D.parents));out=D/'independent-output-prefilter';terminal=json.loads((out/'terminal.json').read_bytes());assert terminal['failure'] is None and not (out/'failure.json').exists()
 summary=json.loads((out/'unit4-six-checks-summary.json').read_bytes());assert summary['unit_index']==4 and summary['events']==180 and summary['factor_rows']==23040 and summary['all_six_independent_checks_and_original_per_case_assertions_passed'] is True
 bind=json.loads((out/'binding.json').read_bytes());assert bind['entry_sha256']==COORDINATOR_SHA and summary['actual_production_runtime_manifest_sha256']==bind['actual_production_runtime_manifest_sha256']==m.ACTUAL_MANIFEST_SHA
 assert set(summary['reports'])=={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
 db=D/'complete-unit-0004/replay/sequence-0.sqlite';assert sha(db)==summary['database_sha256']==bind['database_sha256']
 files=[]
 for kind,record in summary['reports'].items():
  path=Path(record['path']);assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'];files.append({'kind':kind,**record})
 assert sha(out/'strict-case-join.json')==summary['strict_per_case_join_sha256']
 helper=load('actual_strict_partial_case_join',m.Q/'verify_partial_report_index.py');joined=helper.verify(out/'strict-case-index.json',sha(out/'strict-case-index.json'));assert joined['counts']['cases']==1 and joined['counts']['events']==180 and joined['counts']['rows']==23040
 source_receipt=json.loads((D/'collection-receipt.json').read_bytes())
 for row in source_receipt['artifacts'].values():assert Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256']
 prefix=json.loads((D/'original-84-committed-output-prefix-control.json').read_bytes());assert prefix['prefix_byte_exact'] is True and prefix['original_committed_events']==84 and prefix['candidate_complete_events']==180
 for path in [out/'binding.json',out/'terminal.json',out/'unit4-six-checks-summary.json',out/'strict-case-index.json',out/'strict-case-join.json',D/'candidate-production-readback-and-prefix-assessment.json',D/'original-84-committed-output-prefix-control.json',driver,m.Q/'qualified_query_cache_entry.py',m.Q/'full-unit0-control-terminal-readback.json']+[out/(k+'.log') for k in summary['reports']]:
  files.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
 result={'at':datetime.datetime.now().astimezone().isoformat(),'unit_index':4,'seed':u['seed'],'sequence_id':u['sequence_id'],'delay_us':u['delay_us'],'events':180,'factor_rows':23040,'database':{'path':str(db),'sha256':sha(db)},'observed_supervisor_exit_code':a.observed_supervisor_exit_code,'complete_unit4_six_independent_checks_passed':True,'exact_full81_per_case_assertions_passed':True,'original84_prediction_prefix_byte_exact':True,'actual_production_runtime_manifest_sha256':m.ACTUAL_MANIFEST_SHA,'source_chain_not_rewritten':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'complete_SHA_readback':files,'complete_case_for_future_full81_join':json.loads((out/'strict-case-index.json').read_bytes())['cases'][0],'full81_accepted':False,'independent_metrics_complete':False,'formal_same_resource_comparison':False,'full_A_K_complete':False,'teacher_modified':False,'source_data_deleted':False}
 with (out/'unit4-six-checks-terminal-full-readback.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({'unit':4,'six_independent_checks_and_full_readback_passed':True,'events':180,'factor_rows':23040,'full81_accepted':False}))
if __name__=='__main__':main()
