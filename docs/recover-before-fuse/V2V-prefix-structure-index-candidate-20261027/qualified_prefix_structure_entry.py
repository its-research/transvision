"""Separately qualified fresh-state entry; frozen manifests and live checkers are never changed."""
import argparse, ast, datetime, hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path
P=Path(__file__).resolve().parent
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
MANIFEST=V/'persistent-oracle-bindings-20261024/manifest.json'
MANIFEST_SHA='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'
PROOF=P/'full-unit0-control-terminal-readback.json'
PROOF_SHA='fa791248bc2990275139f7853efb98bfd5d7a6fe65e5bb752a8e3ffd5eb04853'
CANDIDATE=P/'oracle_prefix_structure_candidate.py'
CANDIDATE_SHA='43c3d1cbd828931ccd4e6ca48bda91d262299ed0e4ad0fc45d3d8ff3d4e34636'
ORIGINAL_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
BLAS_SHA='dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def validate_qualification():
 assert not sys.flags.optimize and sha(PROOF)==PROOF_SHA
 proof=json.loads(PROOF.read_bytes())
 assert proof['actual_wait_returncode']==0 and proof['complete_unit0_control_passed'] and proof['complete_result_exact_to_original']
 assert (proof['states'],proof['events'],proof['predictions'])==(340873,147,17544)
 assert proof['max_abs_error']==6.6631145045903395e-12 and proof['candidate_sha256']==CANDIDATE_SHA
 assert proof['independent_original_observation_recomputation'] and not proof['Gaussian_state_reuse']
 assert not proof['old_unit3_terminal_gate_bypassed'] and proof['unit3_terminal_status_unchanged']
 for row in proof['full_byte_SHA_readback']:
  assert Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256'],row['path']
 # Preserve qualification chain to the original frozen source.
 prior_entry=P.parent/'V2V-fresh-state-query-cache-candidate-20261027/qualified_query_cache_entry.py'
 assert sha(prior_entry)=='278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912'
 previous=load('prior_qualified_source_chain',prior_entry);manifest=previous.validate_qualification()
 assert sha(MANIFEST)==MANIFEST_SHA and manifest['atol']==manifest['rtol']==1e-8
 original=Path(manifest['sources']['fresh_state']['path']);assert sha(original)==ORIGINAL_SHA and sha(CANDIDATE)==CANDIDATE_SHA
 def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}
 old,new=funcs(original),funcs(CANDIDATE)
 for name in ('digest','wrap','predict','fresh_history','close'):assert old[name]==new[name]
 def kernel(path):return next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='Kernel')
 baseline=P.parent/'V2V-fresh-state-query-cache-candidate-20261027/oracle_query_cache_candidate.py'
 assert sha(baseline)=='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
 assert ast.dump(kernel(baseline),include_attributes=False)==ast.dump(kernel(CANDIDATE),include_attributes=False)
 assert sha(P/'blas_readonly.py')=='bceb89b6bf99ac9d5b24c528f2e76c6cdc8b9a723ac436c6737d24c055b6974d'
 return manifest

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--database',type=Path);ap.add_argument('--database-sha256');ap.add_argument('--output',type=Path);a=ap.parse_args()
 validate_qualification()
 if a.preflight_only:print(json.dumps({'source_and_complete_control_bound':True,'numeric_execution':False}));return
 assert a.database and a.database.is_absolute() and len(a.database_sha256)==64 and a.output and a.output.is_absolute() and not a.output.exists()
 for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):assert os.environ.get(key)=='1'
 import numpy
 from blas_readonly import inspect_numpy_blas
 pools=inspect_numpy_blas(numpy);assert numpy.__version__=='1.26.4' and len(pools)==1 and pools[0]['sha256']==BLAS_SHA
 assert sha(a.database)==a.database_sha256
 a.output.mkdir(parents=True,exist_ok=False)
 started=time.monotonic();cpu=time.process_time()
 binding={'kind':'fresh_state','entry_sha256':sha(__file__),'manifest_sha256':MANIFEST_SHA,'original_source_sha256':ORIGINAL_SHA,'qualified_candidate_sha256':CANDIDATE_SHA,'qualification_readback_sha256':PROOF_SHA,'database':str(a.database),'database_sha256':a.database_sha256,'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'BLAS':pools,'NumPy':numpy.__version__,'automatic_retry':False,'original_checker_replaced':False}
 (a.output/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
 try:
  module=load('qualified_prefix_structure_oracle',CANDIDATE);assert module.ATOL==module.RTOL==1e-8
  def progress(row):print(json.dumps({'kind':'fresh_state','qualified_prefix_structure':True,'progress':row}),flush=True)
  result=module.verify_database(a.database,a.database_sha256,progress)
  assert sha(a.database)==a.database_sha256
  validate_qualification()
  report={'binding':binding,'result':result,'wall_seconds':time.monotonic()-started,'CPU_seconds':time.process_time()-cpu,'full_tracker_accepted':False,'formal_same_resource_measurement':False}
  (a.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'fresh_state_passed':True,'states':result['states'],'events':result['events'],'predictions':result['predictions']}),flush=True)
 except BaseException as e:
  (a.output/'failure.json').write_text(json.dumps({'binding':binding,'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
