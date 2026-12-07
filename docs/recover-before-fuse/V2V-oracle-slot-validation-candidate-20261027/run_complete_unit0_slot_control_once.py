"""Full previously accepted unit0 control for slot-set validation; refuses overlap with current qualified unit3 and low memory."""
from pathlib import Path
import argparse,ast,datetime,hashlib,importlib.util,json,os,re,subprocess,sys,time,traceback
P=Path(__file__).resolve().parent;Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027'
EXPECTED=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/independent-provenance-fix/fresh_state/result.json')
EXPECTED_SHA='6aa0cfd9454f6ec849787022233ebed53aa578d464631d7ee8bb53e086e9e929'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--execute-once',action='store_true');args=a.parse_args();assert not sys.flags.optimize
 pins=json.loads((P/'full-control-source-pins.json').read_bytes());assert sha(P/'candidate-preparation.json')==pins['preparation'];prep=json.loads((P/'candidate-preparation.json').read_bytes());candidate=Path(prep['candidate_source']);original=Path(prep['qualified_query_cache_source']);assert sha(candidate)==pins['candidate']==prep['candidate_SHA256'];assert sha(original)==prep['qualified_query_cache_SHA256']=='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
 assert sha(P/'synthetic-slot-equivalence-result.json')==pins['synthetic_result'];s=json.loads((P/'synthetic-slot-equivalence-result.json').read_bytes());assert s['synthetic_groups_comparisons']==350 and s['synthetic_output_comparisons']==20 and len(s['same_rejection_controls'])==7 and s['group_and_output_bytes_exact']
 def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}
 def methods(path):return {n.name:ast.dump(n,include_attributes=False) for c in ast.parse(path.read_bytes()).body if isinstance(c,ast.ClassDef) and c.name=='Kernel' for n in c.body if isinstance(n,ast.FunctionDef)}
 assert funcs(candidate)==funcs(original);old,new=methods(original),methods(candidate);assert {k for k in old if old[k]!=new[k]}=={'groups'}
 assert sha(EXPECTED)==EXPECTED_SHA;expected=json.loads(EXPECTED.read_bytes());assert (expected['result']['states'],expected['result']['events'],expected['result']['predictions'])==(340873,147,17544)
 assert sha(Q/'full-unit0-control-terminal-readback.json')=='a5de6c5a062f2692ea17642107add9bdfa9678e48496436bab5087a8de9d57a7';assert sha(Q/'blas_readonly.py')=='bceb89b6bf99ac9d5b24c528f2e76c6cdc8b9a723ac436c6737d24c055b6974d'
 memory=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);free=int(re.search(r'free percentage:\s*(\d+)%',memory).group(1));process=subprocess.run(['ps','-p','40623','-o','command='],capture_output=True,text=True);overlap='qualified_query_cache_entry.py' in process.stdout;admitted=free>=65 and not overlap
 resource={'at':datetime.datetime.now().astimezone().isoformat(),'free_memory_percent':free,'minimum_start_free_percent':65,'current_qualified_unit3_still_live':overlap,'admitted':admitted,'numeric_execution':False}
 if not args.execute_once or not admitted:print(json.dumps({'preflight_passed':True,'resource':resource,'real_database_control_started':False}));return
 for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(key)=='1'
 import numpy as np
 assert np.__version__=='1.26.4';blas=load('slot_control_blas_inspection',Q/'blas_readonly.py').inspect_numpy_blas(np);assert blas[0]['sha256']=='dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7'
 database=Path(expected['binding']['database']);dbsha=expected['binding']['database_sha256'];assert sha(database)==dbsha
 out=P/'full-unit0-slot-control-once';out.mkdir(exist_ok=False);binding={'at':datetime.datetime.now().astimezone().isoformat(),'entry_SHA256':sha(__file__),'candidate_SHA256':sha(candidate),'qualified_reference_SHA256':sha(EXPECTED),'database':str(database),'database_SHA256':dbsha,'resources':resource,'BLAS':blas,'pid':os.getpid(),'original_live_sources_replaced':False,'automatic_retry':False}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');start=time.monotonic();cpu=time.process_time()
 try:
  module=load('slot_control_candidate_oracle',candidate);assert module.ATOL==module.RTOL==1e-8
  result=module.verify_database(database,dbsha,lambda x:print(json.dumps({'kind':'fresh_state_slot_control','progress':x}),flush=True))
  assert result==expected['result'];assert sha(database)==dbsha and sha(candidate)==binding['candidate_SHA256'] and sha(EXPECTED)==EXPECTED_SHA
  report={'binding':binding,'result':result,'complete_original_result_fields_exact':True,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'V2V_accepted_unit_count_increased':False,'formal_same_resource_cost':False,'full81_or_A_K_accepted':False}
  (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'full_control_passed':True,'result':result}),flush=True)
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'binding':binding,'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
