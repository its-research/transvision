"""One full independent candidate control, after fresh measured host admission, preserving existing local work."""
import argparse, ast, datetime, hashlib, importlib.util, json, os, subprocess, time
from pathlib import Path
P=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
WAVE=BASE/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026'
GOLD=WAVE.parent/'unit0-six-checks-terminal-readback-20261026.json'
GOLD_SHA='016be6ba1a9113ca27b4b38ac7369d0feeeabae4d5e1f6c1c4adffb86433e1d8'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(path):
 s=importlib.util.spec_from_file_location('query_cache_full_control',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args();assert not __import__('sys').flags.optimize
 if not args.execute:return {'executed':False,'requires':'--execute only after fresh measured resource admission'}
 # A fresh measured host admission replaces the earlier conservative wait-only gate.
 import socket,re
 admission_path=P/'parallel-full-control-resource-admission.json'
 if not admission_path.exists():return {'executed':False,'admitted':False,'reason':'fresh measured resource admission missing'}
 admission=json.loads(admission_path.read_bytes())
 if not admission.get('admitted'):return {'executed':False,'admitted':False,'reason':'physical resource sample did not pass'}
 age=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(admission['at'])).total_seconds()
 assert 0<=age<300 and admission['host']==socket.gethostname()
 assert admission['swapout_delta']==0 and admission['swap_used_growth_bytes']<=1048576
 assert min(admission['before']['memory_free_percentage'],admission['after']['memory_free_percentage'])>=40
 current_pressure=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True)
 if int(re.search(r'free percentage:\s*(\d+)%',current_pressure).group(1))<40:return {'executed':False,'admitted':False,'reason':'memory pressure changed before launch'}
 assert sha(GOLD)==GOLD_SHA;gold=json.loads(GOLD.read_bytes());assert gold['six_declared_checks_completed']
 prep=json.loads((P/'preparation.json').read_text());original=Path(prep['original_source']);candidate=Path(prep['candidate_source']);assert sha(original)==prep['original_sha256'] and sha(candidate)==prep['candidate_sha256']
 def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}
 assert funcs(original)==funcs(candidate)
 for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):assert os.environ.get(key)=='1'
 import numpy
 from blas_readonly import inspect_numpy_blas
 assert sha(P/'blas_readonly.py')=='bceb89b6bf99ac9d5b24c528f2e76c6cdc8b9a723ac436c6737d24c055b6974d'
 pools=inspect_numpy_blas(numpy);assert pools==admission['BLAS'] and numpy.__version__==admission['NumPy_version']
 assert prep['candidate_sha256']==admission['candidate_sha256']
 # Resource evidence is retained; caller must review live memory before --execute, no claim of isolated cost measurement.
 resources={'memory':subprocess.check_output(['/usr/bin/vm_stat'],text=True),'processes':subprocess.check_output(['ps','-axo','pid,rss,%cpu,comm'],text=True),'threadpools':pools,'parallel_admission':admission}
 out=P/'full-unit0-control-once';assert not out.exists();out.mkdir()
 binding={'at':datetime.datetime.now().astimezone().isoformat(),'candidate_sha256':prep['candidate_sha256'],'original_sha256':prep['original_sha256'],'reference_sha256':GOLD_SHA,'resource_evidence':resources,'scope':'complete frozen unit0 fresh-state equivalence control, not full81 acceptance or isolated performance'}
 (out/'binding.json').write_text(json.dumps(binding,indent=2))
 rows={r['name']:r for r in gold['full_byte_SHA_readback']};db=Path(rows['database']['path']);reference=Path(rows['fresh_state']['path']);assert sha(db)==rows['database']['sha256'] and sha(reference)==rows['fresh_state']['sha256']
 module=load(candidate);assert module.ATOL==module.RTOL==1e-8
 started=time.monotonic();cpu=time.process_time()
 def progress(row):print(json.dumps({'phase':'full_candidate_state_control','progress':row}),flush=True)
 result=module.verify_database(db,rows['database']['sha256'],progress)
 elapsed=time.monotonic()-started;cpu_used=time.process_time()-cpu
 expected=json.loads(reference.read_bytes())['result']
 for key in ['sequence','database_sha256','states','events','predictions','atol','rtol','stored_states_and_chosen_outputs_checked','identity_search_and_partition_bound_acceptance','paper_performance_complete']:assert result[key]==expected[key],key
 assert (result['states'],result['events'],result['predictions'])==(340873,147,17544)
 assert sha(db)==rows['database']['sha256'] and sha(candidate)==prep['candidate_sha256'] and sha(original)==prep['original_sha256']
 report={'binding':binding,'result':result,'complete_control_passed':True,'wall_seconds':elapsed,'CPU_seconds':cpu_used,'full81_accepted':False,'original_live_checker_replaced':False,'formal_same_resource_speedup_proven':False}
 (out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False));return {'executed':True,'complete_control_passed':True,'result_path':str(out/'result.json'),'full81_accepted':False}
if __name__=='__main__':print(json.dumps(main()))
