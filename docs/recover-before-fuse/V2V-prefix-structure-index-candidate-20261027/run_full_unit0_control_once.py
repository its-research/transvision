"""New structure-index full-unit equivalence control. No production task changes."""
import argparse,ast,datetime,hashlib,importlib.util,json,os,re,resource,shutil,socket,sqlite3,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027'
B=Path('/Volumes/Data/test/recover-before-fuse')
GOLD=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/unit0-six-checks-terminal-readback-20261026.json'
GOLD_SHA='016be6ba1a9113ca27b4b38ac7369d0feeeabae4d5e1f6c1c4adffb86433e1d8'
CANDIDATE=P/'oracle_prefix_structure_candidate.py';CANDIDATE_SHA='43c3d1cbd828931ccd4e6ca48bda91d262299ed0e4ad0fc45d3d8ff3d4e34636'
OUT=P/'full-unit0-control-once'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def pins():
 assert not sys.flags.optimize and sha(CANDIDATE)==CANDIDATE_SHA and sha(GOLD)==GOLD_SHA
 original=Q/'oracle_query_cache_candidate.py';assert sha(original)=='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
 def nodes(f):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(f.read_bytes()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 a,b=nodes(original),nodes(CANDIDATE);assert all(a[k]==b[k] for k in ('digest','wrap','predict','fresh_history','close','Kernel'))
 gold=json.loads(GOLD.read_bytes());assert gold['six_declared_checks_completed'];rows={r['name']:r for r in gold['full_byte_SHA_readback']}
 db=Path(rows['database']['path']);ref=Path(rows['fresh_state']['path']);assert sha(ref)==rows['fresh_state']['sha256']
 return db,ref,rows['database']['sha256']
def sample():
 pressure=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);vm=subprocess.check_output(['/usr/bin/vm_stat'],text=True);swap=subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage'],text=True)
 return {'at':datetime.datetime.now().astimezone().isoformat(),'free_percent':int(re.search(r'free percentage:\s*(\d+)%',pressure).group(1)),'swapouts':int(re.search(r'Swapouts:\s*(\d+)',vm).group(1)),'swap_used_bytes':int(float(re.search(r'used\s*=\s*([\d.]+)M',swap).group(1))*1024**2)}
def estimate(db):
 c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True);parts=[]
 for component, in c.execute('SELECT component FROM component_catalog ORDER BY component'):
  raw=c.execute(f'SELECT coalesce(sum(length(raw)),0) FROM pc{component}_observations').fetchone()[0]
  prefixes=c.execute(f'SELECT count(*) FROM pc{component}_prefixes').fetchone()[0];parts.append((raw,prefixes))
 c.close()
 # New checker LRU4, raw JSON decode factor8; index4096B/prefix,
 # allocator/runtime512MiB. Original fixture/index peak separately measured.
 return {'raw_top4_bytes':sum(sorted((x[0] for x in parts),reverse=True)[:4]),'largest_prefix_count':max(x[1] for x in parts),'estimated_peak_bytes':8*sum(sorted((x[0] for x in parts),reverse=True)[:4])+4096*max(x[1] for x in parts)+512*1024**2,'required_host_reserve_bytes':4*1024**3}
def child():
 db,reference,digest=pins();assert sha(db)==digest
 for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):assert os.environ.get(key)=='1'
 inspector=Q/'blas_readonly.py';assert sha(inspector)=='bceb89b6bf99ac9d5b24c528f2e76c6cdc8b9a723ac436c6737d24c055b6974d'
 import numpy as np
 blas=load('readonly_blas',inspector).inspect_numpy_blas(np)
 started=time.monotonic();cpu=time.process_time();m=load('complete_structure_candidate',CANDIDATE)
 result=m.verify_database(db,digest,lambda row:print(json.dumps({'phase':'fresh_state','progress':row}),flush=True))
 expected=json.loads(reference.read_bytes())['result'];assert result==expected,{'candidate':result,'original':expected}
 assert (result['states'],result['events'],result['predictions'])==(340873,147,17544)
 assert sha(db)==digest and sha(CANDIDATE)==CANDIDATE_SHA
 report={'at':datetime.datetime.now().astimezone().isoformat(),'complete_result_exact':True,'result':result,'wall_seconds':time.monotonic()-started,'CPU_seconds':time.process_time()-cpu,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'BLAS':blas,'full81_accepted':False,'full_A_K_complete':False,'deployed':False,'formal_same_resource_speedup_proven':False}
 (OUT/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'complete_unit0_equivalence_passed':True}),flush=True)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true');ap.add_argument('--child',action='store_true');args=ap.parse_args()
 if args.child:return child()
 db,reference,digest=pins();bound=estimate(db)
 if not args.execute:print(json.dumps({'preflight_passed':True,'resource_estimate':bound,'executed':False}));return
 assert not OUT.exists(),'once-only output exists'
 before=sample();time.sleep(30);after=sample();total=int(subprocess.check_output(['/usr/sbin/sysctl','-n','hw.memsize'],text=True));available=total*min(before['free_percent'],after['free_percent'])//100
 admitted=available-bound['estimated_peak_bytes']>=bound['required_host_reserve_bytes'] and after['swapouts']==before['swapouts'] and after['swap_used_bytes']-before['swap_used_bytes']<=1048576 and shutil.disk_usage(P).free>=2*1024**3
 evidence={'at':datetime.datetime.now().astimezone().isoformat(),'host':socket.gethostname(),'before':before,'after':after,'bound':bound,'admitted':admitted,'candidate_sha256':CANDIDATE_SHA,'previous_slot_candidate65percent_gate_unchanged':True,'existing_processes_modified':False}
 admission=P/('resource-admission-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json');admission.write_text(json.dumps(evidence,indent=2)+'\n')
 if not admitted:print(json.dumps({'executed':False,'admitted':False,'evidence':str(admission)}));return
 OUT.mkdir();(OUT/'binding.json').write_text(json.dumps({'candidate_sha256':CANDIDATE_SHA,'entry_sha256':sha(__file__),'reference_receipt_sha256':GOLD_SHA,'resource_admission':evidence,'coordinator_pid':os.getpid(),'automatic_retry':False},indent=2)+'\n')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
 with (OUT/'child.log').open('x') as log:
  proc=subprocess.Popen([sys.executable,__file__,'--child'],stdout=log,stderr=subprocess.STDOUT,env=env)
  (OUT/'started.json').write_text(json.dumps({'pid':proc.pid,'at':datetime.datetime.now().astimezone().isoformat()},indent=2)+'\n');code=proc.wait()
 (OUT/'observed-child-exit-code.json').write_text(json.dumps({'pid':proc.pid,'actual_wait_returncode':code,'at':datetime.datetime.now().astimezone().isoformat()},indent=2)+'\n')
 if code!=0:
  (OUT/'failure.json').write_text(json.dumps({'child_exit_code':code,'automatic_retry':False})+'\n');raise SystemExit(code)
 assert (OUT/'result.json').exists();print(json.dumps({'complete_control_passed':True,'actual_child_exit_code':code,'result':str(OUT/'result.json')}))
if __name__=='__main__':main()
