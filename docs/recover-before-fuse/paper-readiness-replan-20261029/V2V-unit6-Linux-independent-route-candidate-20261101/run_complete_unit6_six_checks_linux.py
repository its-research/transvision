"""Six original independent checks on a fully collected actual optimized unit6.
Only fresh-state query transport uses the already qualified identical-math cache.
No tracker execution; no automatic retry; all outputs retained.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,subprocess,sys,tarfile,time,traceback
P=Path(__file__).resolve().parent
U=P.parent/'V2V-unit6-held-original-complete-preparation-20261030'
ROUTE=P/'route-source-pins.json'
ROUTE_SHA='8abfa79cf6b8e09d76acb32312c6c09ca71ea7fcd54b62296666d2603a10535a'
ORIGINAL_COORDINATOR_SHA='d4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211'
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
Q=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/V2V-fresh-state-query-cache-candidate-20261027')
DRIVER=V/'ubuntu26-full-replay-20261025/verify_collected_case_provenance_fix_candidate.py'
DRIVER_SHA='99336fea75795b30cb0d1fb2195cc18c67723c34bd3905f3eabe171fd97fb885'
QUALIFIED_SHA='278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912'
PARTIAL_SHA='ef039168218afbaaaf6a673d680e5603b88fb84f1f43220830f3af9c43d3efb5'
ACTUAL_MANIFEST_SHA='dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def source_preflight():
 assert sys.platform=='linux' and not sys.flags.optimize and sha(DRIVER)==DRIVER_SHA
 assert sha(U/'run_complete_unit6_six_checks.py')==ORIGINAL_COORDINATOR_SHA
 m=load('unchanged_original_case_binding',DRIVER);m.require_frozen_inputs();u,ck,source,binding,case=m.select_case(6)
 assert (u['seed'],u['events'],u['expected_original_factor_rows'])==(1337,304,38754)
 q=load('explicit_Linux_qualified_cache_adapter',P/'qualified_query_cache_linux_entry.py')
 q.validate_complete_qualification(ROUTE,ROUTE_SHA)
 from runtime_readonly import inspect_numpy_blas
 import numpy
 inspect_numpy_blas(numpy)
 return m,u,ck,source,binding,case,q

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--collected',type=Path);ap.add_argument('--execution-contract',type=Path);a=ap.parse_args()
 m,u,ck,source,binding,case,q=source_preflight()
 if a.preflight_only:print(json.dumps({'original_frozen_sources_and_input_bindings_passed':True,'already_qualified_fresh_state_query_cache_bound':True,'scope_events':304,'factor_rows':38754,'numeric_executed':False}));return
 assert a.collected and a.execution_contract
 auth=json.loads(a.execution_contract.read_bytes());assert auth['unit_index']==6 and auth['events']==304 and auth['factor_rows']==38754 and auth['first_attempt_only'] is True and auth['independent_pipeline_sha256']==ORIGINAL_COORDINATOR_SHA and auth['bootstrap_sha256']==sha(U/'unit6-qualified-output-prefilter-bootstrap.py')
 D=a.collected.absolute();assert D.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(p.is_symlink() for p in (D,*D.parents))
 transport=json.loads((D/'candidate-production-readback-assessment.json').read_bytes());assert transport['registered_and_all_replay_member_full_SHA_reread'] is True and transport['complete_production_events']==304 and transport['actual_runtime_manifest_sha256']==ACTUAL_MANIFEST_SHA
 receipt=json.loads((D/'collection-receipt.json').read_bytes());assert receipt['status']=='completed' and receipt['all_replay_members_full_SHA']
 for r in receipt['artifacts'].values():assert Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256']
 seal=json.loads((D/'complete-unit-seal.json').read_bytes());db=D/'complete-unit-0006/replay/sequence-0.sqlite';dbsha=seal['files']['sequence-0.sqlite']['sha256'];assert sha(db)==dbsha and seal['events']==304
 out=D/'independent-output-prefilter';assert not out.exists();out.mkdir();started=time.monotonic();failure=None
 save(out/'binding.json',{'at':datetime.datetime.now().astimezone().isoformat(),'unit':u,'execution_contract_sha256':sha(a.execution_contract),'entry_sha256':sha(__file__),'database_sha256':dbsha,'actual_production_runtime_manifest_sha256':ACTUAL_MANIFEST_SHA,'qualified_state_entry_sha256':QUALIFIED_SHA,'original_other_numeric_entries_unchanged':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'runtime_adapter':'Linux_observed_inherited_resources_v1','runtime_route_sha256':ROUTE_SHA,'resource_settings_changed':False,'SSH112_resource_caps_added':False,'automatic_retry':False})
 try:
  import psutil
  assert psutil.virtual_memory().available>2*1024**3
  archive=Path(binding['scorer_output_archive']['path']);assert sha(archive)==binding['scorer_output_archive']['sha256'];npz=out/'original-scorer-inputs.npz'
  with tarfile.open(archive) as tar:
   member=tar.getmember(case['scorer_inputs_member']);assert member.isfile() and member.size==case['scorer_inputs']['bytes']
   with npz.open('xb') as f:shutil_copy(tar.extractfile(member),f)
  assert sha(npz)==case['scorer_inputs']['sha256']
  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
  def run(name,args):
   wall=time.monotonic()
   with (out/(name+'.log')).open('x') as log:
    child=subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=log,stderr=subprocess.STDOUT,env=env)
    while True:
     try:code=child.wait(timeout=30);break
     except subprocess.TimeoutExpired:
      try:proc=psutil.Process(child.pid);c=proc.cpu_times();cpu=c.user+c.system;rss=proc.memory_info().rss
      except psutil.NoSuchProcess:cpu=None;rss=None
      print(json.dumps({'stage':name,'PID':child.pid,'wall_seconds':time.monotonic()-wall,'CPU_seconds':cpu,'RSS_bytes':rss}),flush=True)
   assert code==0,'Independent '+name+' failed; preserve and do not retry'
   print(json.dumps({'stage':name,'completed':True,'wall_seconds':time.monotonic()-wall}),flush=True)
  collection=V/'full81-collected-20261024T0134';raw=out/'raw.json';factor=out/'factors.json'
  run('raw',[V/'v2v_database_admission_configuration_fix_candidate.py','--seed',u['seed'],'--delay-us',u['delay_us'],'--database',db,'--database-sha',dbsha,'--checkpoint',ck,'--checkpoint-sha',u['checkpoint_sha256'],'--collection',collection,'--collection-receipt-sha',sha(collection/'collection-receipt.json'),'--join-sha',sha(collection/'independent-join.json'),'--frozen-source',V/'frozen-independent-raw-cache203-context.py','--replay-plan',db.parent/'plan.json','--replay-plan-sha',seal['files']['plan.json']['sha256'],'--output',raw])
  run('factors',[V/'verify_persistent_factors_configuration_fix_candidate.py','--database',db,'--database-sha256',dbsha,'--raw-report',raw,'--raw-report-sha256',sha(raw),'--source-report',source['path'],'--source-report-sha256',source['sha256'],'--checkpoint',ck,'--checkpoint-sha256',u['checkpoint_sha256'],'--weights',ck.parent/'weights.pt','--inputs',npz,'--collection',collection,'--collection-receipt-sha256',sha(collection/'collection-receipt.json'),'--join-sha256',sha(collection/'independent-join.json'),'--output',factor])
  reports={'raw':raw,'factors':factor}
  for kind in ('structure','causal','fresh_state','conditional_action_search'):
   args=[P/'qualified_query_cache_linux_entry.py','--route',ROUTE,'--route-sha256',ROUTE_SHA,'--database',db,'--database-sha256',dbsha,'--output',out/kind] if kind=='fresh_state' else [V/'run_frozen_semantic_check.py','--kind',kind,'--manifest-sha256',q.MANIFEST_SHA,'--database',db,'--database-sha256',dbsha,'--output',out/kind]
   run(kind,args);reports[kind]=out/kind/'result.json'
  index={'cases':[dict(seed=u['seed'],sequence_id=u['sequence_id'],delay_us=u['delay_us'],database={'path':str(db),'sha256':dbsha},**{k:{'path':str(p),'sha256':sha(p)} for k,p in reports.items()})],'scope':'Only complete unit6; original full81 remaining coverage not inferred'}
  indexpath=out/'strict-case-index.json';save(indexpath,index);helper=load('strict_source_aware_Linux_partial_join',P/'read_linux_source_aware_cases.py');joined=helper.verify(indexpath,sha(indexpath),ROUTE,ROUTE_SHA);assert joined['counts']['cases']==1 and joined['counts']['events']==304 and joined['counts']['rows']==38754
  save(out/'strict-case-join.json',joined);assert sha(db)==dbsha;m.require_frozen_inputs();q.validate_complete_qualification(ROUTE,ROUTE_SHA)
  readback={}
  for k,p in reports.items():readback[k]={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
  save(out/'unit6-six-checks-summary.json',{'at':datetime.datetime.now().astimezone().isoformat(),'unit_index':6,'events':304,'factor_rows':38754,'database_sha256':dbsha,'actual_production_runtime_manifest_sha256':ACTUAL_MANIFEST_SHA,'reports':readback,'strict_per_case_join_sha256':sha(out/'strict-case-join.json'),'all_six_independent_checks_and_original_per_case_assertions_passed':True,'supervisor_observed_exit_still_required':True,'full81_accepted':False,'formal_same_resource_comparison':False,'teacher_modified':False,'automatic_retry':False});print('Complete unit6 six-check results ready for terminal SHA readback.',flush=True)
 except BaseException:
  failure=traceback.format_exc();save(out/'failure.json',{'traceback':failure,'automatic_retry':False,'source_data_deleted':False});raise
 finally:save(out/'terminal.json',{'wall_seconds':time.monotonic()-started,'failure':failure,'automatic_retry':False,'full81_accepted':False})
def shutil_copy(a,b):
 import shutil
 shutil.copyfileobj(a,b,1024**2)
if __name__=='__main__':main()
