"""New complete independent two-check run; never infer or repair an old exit code."""
import argparse,datetime,hashlib,importlib.util,json,os,re,shutil,socket,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027';OUT=P/'unit3-direct-observed-checks-once'
ORIGINAL=Q/'complete_unit3_remaining_once.py';ORIGINAL_SHA='d6613a10686ae89e439388c08e564dcb9639465149b08b02d1fa7b3aa763872d'
ENTRY=P/'qualified_prefix_structure_entry.py';ENTRY_SHA='d8b1154c9e9b9b4dc64ec37f6e1d706f06014915de6c5dcb360c2d1feb9a2777'
RESOURCE_ENTRY=P/'run_full_unit0_control_once.py';RESOURCE_SHA='5bb763ec06c31a0a6db5e3948ccbbd8d6c7d7583f0a1e11d2b79d8466a65609d'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def inputs():
 assert not sys.flags.optimize and sha(ORIGINAL)==ORIGINAL_SHA and sha(ENTRY)==ENTRY_SHA and sha(RESOURCE_ENTRY)==RESOURCE_SHA
 original=load('original_unit3_four_report_binding',ORIGINAL);data=original.validate_inputs();qualified=load('qualified_structure_validation',ENTRY);qualified.validate_qualification()
 assert data['states']==445762 and data['events']==198 and data['predictions']==61078
 assert data['unit']['expected_original_factor_rows']==25344
 return original,data,qualified

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true');a=ap.parse_args();original,data,q=inputs();resource=load('measured_structure_resource_contract',RESOURCE_ENTRY);bound=resource.estimate(original.DB)
 if not a.execute:print(json.dumps({'source_and_four_reports_preflight_passed':True,'two_new_complete_checks_required':['fresh_state','conditional_action_search'],'states':445762,'events':198,'predictions':61078,'resource_bound':bound,'numeric_execution':False,'old_terminal_gate_changed':False}));return
 assert not OUT.exists(),'once-only new output exists'
 # Avoid launching if the preserved original state check already finished.
 if (original.D/'independent/fresh_state/result.json').exists():
  print(json.dumps({'executed':False,'reason':'original state report now exists; preserve and collect original completion'}));return
 before=resource.sample();time.sleep(30);after=resource.sample();total=int(subprocess.check_output(['/usr/sbin/sysctl','-n','hw.memsize'],text=True));available=total*min(before['free_percent'],after['free_percent'])//100
 admitted=available-bound['estimated_peak_bytes']>=bound['required_host_reserve_bytes'] and after['swapouts']==before['swapouts'] and after['swap_used_bytes']-before['swap_used_bytes']<=1048576 and shutil.disk_usage(P).free>=2*1024**3
 admission={'at':datetime.datetime.now().astimezone().isoformat(),'before':before,'after':after,'bound':bound,'admitted':admitted,'host':socket.gethostname(),'old_slot_candidate65percent_gate_unchanged':True}
 gate=P/('unit3-direct-resource-admission-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json');gate.write_text(json.dumps(admission,indent=2)+'\n')
 if not admitted:print(json.dumps({'executed':False,'resource_admitted':False,'evidence':str(gate)}));return
 OUT.mkdir();binding={'at':datetime.datetime.now().astimezone().isoformat(),'coordinator_pid':os.getpid(),'entry_sha256':sha(__file__),'qualified_entry_sha256':ENTRY_SHA,'qualification_readback_sha256':q.PROOF_SHA,'database_sha256':original.DB_SHA,'four_original_reports':data['reports'],'resource_admission':admission,'old_two_reports_reused':False,'old_exit_code_inferred_or_modified':False,'existing_processes_or_teacher_modified':False,'automatic_retry':False}
 (OUT/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='');exits={}
 try:
  for kind,args in [('fresh_state',[ENTRY,'--database',original.DB,'--database-sha256',original.DB_SHA,'--output',OUT/'fresh_state']),('conditional_action_search',[original.V/'run_frozen_semantic_check.py','--kind','conditional_action_search','--manifest-sha256',data['original_manifest_sha256'],'--database',original.DB,'--database-sha256',original.DB_SHA,'--output',OUT/'conditional_action_search'])]:
   with (OUT/(kind+'.log')).open('x') as log:
    child=subprocess.Popen([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,env=env)
    (OUT/(kind+'-started.json')).write_text(json.dumps({'pid':child.pid,'at':datetime.datetime.now().astimezone().isoformat()},indent=2)+'\n');code=child.wait()
   exits[kind]={'actual_wait_returncode':code,'pid':child.pid,'at':datetime.datetime.now().astimezone().isoformat()};(OUT/(kind+'-actual-exit.json')).write_text(json.dumps(exits[kind],indent=2)+'\n');assert code==0,(kind,code)
   print(json.dumps({'phase':kind,'completed_with_actual_wait_exit_code':code}),flush=True)
  state=json.loads((OUT/'fresh_state/result.json').read_bytes());action=json.loads((OUT/'conditional_action_search/result.json').read_bytes());assert (state['result']['states'],state['result']['events'],state['result']['predictions'])==(445762,198,61078)
  assert state['result']['atol']==state['result']['rtol']==action['result']['atol']==action['result']['rtol']==1e-8
  assert action['result']['events']==198 and action['result']['database_sha256']==original.DB_SHA
  inputs();reports=dict(data['reports'])
  for kind in exits:
   f=OUT/kind/'result.json';reports[kind]={'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)}
  summary={'unit_index':3,'seed':data['unit']['seed'],'sequence_id':data['unit']['sequence_id'],'delay_us':data['unit']['delay_us'],'events':198,'factor_rows':25344,'database':{'path':str(original.DB),'sha256':original.DB_SHA},'reports':reports,'six_checks_completed':True,'four_original_reports_reused':True,'both_new_checks_observed_exit0':True,'actual_child_exit_records':exits,'fresh_state_qualified_prefix_structure':True,'qualification_readback_sha256':q.PROOF_SHA,'old_terminal_gate_modified':False,'old_parent_exit_code_claimed':False,'old_two_reports_reused':False,'existing_processes_or_teacher_modified':False,'full81_accepted':False,'full_A_K_complete':False}
  (OUT/'unit-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({'six_checks_completed':True,'both_new_actual_child_exit_codes':0,'terminal_SHA_collector_pending':True}),flush=True)
 except BaseException as e:
  (OUT/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'actual_child_exit_records':exits,'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
