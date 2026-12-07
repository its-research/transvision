"""Same full numerical checks/gates; release read-only source-preflight process before admission."""
import argparse,datetime,hashlib,importlib.util,json,os,re,resource,shutil,socket,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027';OUT=P/'unit3-direct-observed-checks-once'
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023');D=V/'ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027';DB=D/'complete-unit-0003/replay/sequence-0.sqlite';DB_SHA='1e7d2e801eea9f68bf5f6edf6f127c765f2a563dc669a81c21e093be14c9f835'
V1=P/'run_unit3_direct_observed_checks_once.py';V1_SHA='b469ddabdcf679392e0b1b2f944a90e162c1ffc4dfffa3d68abca5d5f0acc048'
ENTRY=P/'qualified_prefix_structure_entry.py';ENTRY_SHA='d8b1154c9e9b9b4dc64ec37f6e1d706f06014915de6c5dcb360c2d1feb9a2777';PROOF_SHA='fa791248bc2990275139f7853efb98bfd5d7a6fe65e5bb752a8e3ffd5eb04853'
RESOURCE_ENTRY=P/'run_full_unit0_control_once.py';RESOURCE_SHA='5bb763ec06c31a0a6db5e3948ccbbd8d6c7d7583f0a1e11d2b79d8466a65609d'
FOUR=D.parent/'unit3-four-checks-readback-20261027.json';FOUR_SHA='706b7164f7da3aaa082ff2e779c6c78431d2920518aeab3ed7ed229e027153b7';MANIFEST_SHA='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def inputs():
 # Used by the final collector after numeric children terminate, not by this coordinator before launch.
 assert sha(V1)==V1_SHA;return load('collector_original_binding_proxy',V1).inputs()
def lightweight_pins():
 assert not sys.flags.optimize and sha(V1)==V1_SHA and sha(ENTRY)==ENTRY_SHA and sha(RESOURCE_ENTRY)==RESOURCE_SHA and sha(FOUR)==FOUR_SHA
 assert sha(V/'run_frozen_semantic_check.py')=='1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f'
 reports=json.loads(FOUR.read_bytes())['completed_original_checks'];assert set(reports)=={'raw','factors','structure','causal'}
 return reports

def preflight(phase,env):
 stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f');log=P/f'unit3-source-preflight-{stamp}-{phase}.log';timing=log.with_suffix('.time.txt')
 with log.open('x') as out,timing.open('x') as err:
  proc=subprocess.Popen(['/usr/bin/time','-l',sys.executable,str(V1)],stdout=out,stderr=err,env=env);code=proc.wait()
 record={'at':datetime.datetime.now().astimezone().isoformat(),'phase':phase,'actual_wait_returncode':code,'pid':proc.pid,'entry_sha256':V1_SHA,'stdout_path':str(log),'stdout_sha256':sha(log),'timing_path':str(timing),'timing_sha256':sha(timing),'real_numeric_computation':False}
 found=re.search(r'(\d+)\s+maximum resident set size',timing.read_text());record['peak_RSS_bytes']=int(found.group(1)) if found else None
 record_path=log.with_suffix('.record.json');record_path.write_text(json.dumps(record,indent=2)+'\n');assert code==0,record
 row=json.loads(log.read_text().splitlines()[-1]);assert row['source_and_four_reports_preflight_passed'] and row['numeric_execution'] is False and row['old_terminal_gate_changed'] is False
 assert (row['states'],row['events'],row['predictions'])==(445762,198,61078) and row['two_new_complete_checks_required']==['fresh_state','conditional_action_search']
 assert row['resource_bound']['estimated_peak_bytes']==4725821480 and row['resource_bound']['required_host_reserve_bytes']==4294967296
 return record,row['resource_bound']
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true');a=ap.parse_args();reports=lightweight_pins();env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='');first,bound=preflight('before',env)
 if not a.execute:print(json.dumps({'isolated_source_preflight_passed':True,'source_preflight_actual_wait_exit_code':0,'preflight_peak_RSS_bytes':first['peak_RSS_bytes'],'coordinator_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'same_resource_bound':bound,'numeric_execution':False}));return
 assert not OUT.exists(),'once-only numerical output exists'
 if (D/'independent/fresh_state/result.json').exists():print(json.dumps({'executed':False,'reason':'original state report appeared; collect original completion'}));return
 observer=load('unchanged_resource_contract',RESOURCE_ENTRY);before=observer.sample();time.sleep(30);after=observer.sample();total=int(subprocess.check_output(['/usr/sbin/sysctl','-n','hw.memsize'],text=True));available=total*min(before['free_percent'],after['free_percent'])//100
 admitted=available-bound['estimated_peak_bytes']>=bound['required_host_reserve_bytes'] and after['swapouts']==before['swapouts'] and after['swap_used_bytes']-before['swap_used_bytes']<=1048576 and shutil.disk_usage(P).free>=2*1024**3
 admission={'at':datetime.datetime.now().astimezone().isoformat(),'before':before,'after':after,'bound':bound,'admitted':admitted,'host':socket.gethostname(),'preflight_process_exited_and_released':first,'parent_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'resource_gate_unchanged':True}
 gate=P/('unit3-direct-isolated-resource-admission-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json');gate.write_text(json.dumps(admission,indent=2)+'\n')
 if not admitted:print(json.dumps({'executed':False,'resource_admitted':False,'evidence':str(gate)}));return
 OUT.mkdir();binding={'at':datetime.datetime.now().astimezone().isoformat(),'coordinator_pid':os.getpid(),'entry_sha256':sha(__file__),'qualified_entry_sha256':ENTRY_SHA,'qualification_readback_sha256':PROOF_SHA,'database_sha256':DB_SHA,'four_original_reports':reports,'resource_admission':admission,'old_two_reports_reused':False,'old_exit_code_inferred_or_modified':False,'existing_processes_or_teacher_modified':False,'automatic_retry':False};(OUT/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');exits={}
 try:
  for kind,args in [('fresh_state',[ENTRY,'--database',DB,'--database-sha256',DB_SHA,'--output',OUT/'fresh_state']),('conditional_action_search',[V/'run_frozen_semantic_check.py','--kind','conditional_action_search','--manifest-sha256',MANIFEST_SHA,'--database',DB,'--database-sha256',DB_SHA,'--output',OUT/'conditional_action_search'])]:
   with (OUT/(kind+'.log')).open('x') as log:
    child=subprocess.Popen([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,env=env);(OUT/(kind+'-started.json')).write_text(json.dumps({'pid':child.pid,'at':datetime.datetime.now().astimezone().isoformat()},indent=2)+'\n');code=child.wait()
   exits[kind]={'actual_wait_returncode':code,'pid':child.pid,'at':datetime.datetime.now().astimezone().isoformat()};(OUT/(kind+'-actual-exit.json')).write_text(json.dumps(exits[kind],indent=2)+'\n');assert code==0,(kind,code);print(json.dumps({'phase':kind,'completed_with_actual_wait_exit_code':code}),flush=True)
  state=json.loads((OUT/'fresh_state/result.json').read_bytes());action=json.loads((OUT/'conditional_action_search/result.json').read_bytes());assert (state['result']['states'],state['result']['events'],state['result']['predictions'])==(445762,198,61078)
  assert state['result']['atol']==state['result']['rtol']==action['result']['atol']==action['result']['rtol']==1e-8 and action['result']['events']==198 and action['result']['database_sha256']==DB_SHA
  final,_=preflight('after',env);assert lightweight_pins()==reports
  for kind in exits:
   f=OUT/kind/'result.json';reports[kind]={'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)}
  summary={'unit_index':3,'seed':1337,'sequence_id':'testoutput_CAV_data_2022-03-17-10-50-46_0','delay_us':0,'events':198,'factor_rows':25344,'database':{'path':str(DB),'sha256':DB_SHA},'reports':reports,'six_checks_completed':True,'four_original_reports_reused':True,'both_new_checks_observed_exit0':True,'actual_child_exit_records':exits,'source_preflights':[first,final],'fresh_state_qualified_prefix_structure':True,'qualification_readback_sha256':PROOF_SHA,'old_terminal_gate_modified':False,'old_parent_exit_code_claimed':False,'old_two_reports_reused':False,'existing_processes_or_teacher_modified':False,'full81_accepted':False,'full_A_K_complete':False};(OUT/'unit-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({'six_checks_completed':True,'both_new_actual_child_exit_codes':0,'terminal_SHA_collector_pending':True}),flush=True)
 except BaseException as e:
  (OUT/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'actual_child_exit_records':exits,'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
