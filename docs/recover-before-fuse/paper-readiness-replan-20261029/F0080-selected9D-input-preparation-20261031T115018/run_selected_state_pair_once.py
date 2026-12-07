"""One separately authorized selected-action state pair; no search, GT or model."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,sqlite3,sys,time,traceback
P=Path(__file__).resolve().parent
PYTHON='/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
def ref(path):
 p=Path(path);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def save(path,value):
 with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def identity(path):
 s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def validate_authority(a,contract,entry):
 assert a['approved'] is True and a['direct_human_reply_received'] is True
 assert a['scope']=='F0080_event10_original_selected_action_fresh9D_pair_once'
 assert a['contract_SHA']==contract and a['entry_SHA']==entry
 assert a['attempts']==1 and a['sequence']=='0080' and a['seed']==1337 and a['event']==10
 assert a['components']==7 and a['observations']==261 and a['semantic_ATOL_RTOL']==[1e-8,1e-8]
 for key in ['baseline_all_original_outputs_pass_first','original_fresh_oracle_unmodified','raw_support_and_selected_actions_frozen','no_search_or_model_or_GT_or_full_sequence_execution','no_new_CPU_RAM_thread_affinity_GPU_limits','preserve_existing_tasks_and_failed_results']:
  assert a[key] is True
 assert a['automatic_retry'] is False
def normalize(outputs):
 return [dict(p,mean=p['mean'].tolist(),covariance=p['covariance'].tolist()) for p in outputs]
def compare(got,want,oracle,strict):
 a={v['track_id']:v for v in got};b={v['track_id']:v for v in want}
 assert len(a)==len(got) and len(b)==len(want)
 if strict:assert set(a)==set(b)
 maximum=0.;changed=[];within=True
 for key in sorted(set(a)&set(b)):
  x,y=a[key],b[key];different=x['class_label']!=y['class_label']
  if strict:assert not different
  errors={}
  for field in ['mean','covariance','score']:
   xx,yy=oracle.np.asarray(x[field]),oracle.np.asarray(y[field]);assert xx.shape==yy.shape and oracle.np.isfinite(xx).all() and oracle.np.isfinite(yy).all()
   errors[field]=float(oracle.np.max(oracle.np.abs(xx-yy))) if xx.size else 0.
   ok=bool(oracle.np.allclose(xx,yy,atol=1e-8,rtol=1e-8));within=within and ok
   if strict:oracle.close(x[field],y[field])
   different=different or not ok;maximum=max(maximum,errors[field])
  if different:changed.append(dict(track_id=key,errors=errors,class_changed=x['class_label']!=y['class_label']))
 return dict(got_count=len(a),reference_count=len(b),missing=sorted(set(b)-set(a)),added=sorted(set(a)-set(b)),changed_common_above_original_tolerance=changed,max_abs_error=maximum,all_common_values_within_original_tolerance=within,GT_identity_correctness_not_evaluated=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);args=ap.parse_args()
 assert ref(args.authorization)['sha256']==args.authorization_sha256
 contract_pin=ref(P/'execution-contract.json');a=json.loads(args.authorization.read_bytes());validate_authority(a,contract_pin['sha256'],ref(__file__)['sha256'])
 out=P/'state-pair-once';out.mkdir(exist_ok=False);wall=time.monotonic();cpu=time.process_time()
 save(out/'actual-start.json',dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry=ref(__file__),contract=contract_pin,authorization=ref(args.authorization)))
 try:
  assert str(Path(sys.executable).absolute())==PYTHON
  contract=read(contract_pin)
  for pin in contract['code'].values():assert ref(pin['path'])==pin
  inputs=read(contract['source_inputs']);assert ref(inputs['staged_database']['path'])==inputs['staged_database']
  assert identity(inputs['source_database']['path'])==inputs['source_stat_identity_before_after'],'source identity changed; preserve and re-admit, never silently ignore'
  baseline=read(inputs['baseline_actions']);control=read(inputs['control_actions']);complete=read(inputs['qualified_control_receipt'])
  assert complete['complete66_generated_baseline_raw_SHA_parity'] and complete['control_full7_shared_budget_and_independent_trace_verified']
  assert not inputs['state_or_matrix_or_model_function_called'] and inputs['original_observation_count']==261
  spec=importlib.util.spec_from_file_location('original_selected_fresh_state',inputs['fresh_oracle']['path']);oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
  assert oracle.ATOL==oracle.RTOL==1e-8
  db=sqlite3.connect(Path(inputs['staged_database']['path']).as_uri()+'?mode=ro',uri=True)
  try:
   meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};pred_raw,audit_raw=db.execute('SELECT prediction,audit FROM events WHERE ordinal=10').fetchone();prediction,audit=json.loads(pred_raw),json.loads(audit_raw)
   reference=prediction['box_reference_timestamp_us'];decision=prediction['decision_timestamp_us'];ids=sorted(map(int,inputs['components']));assert ids==[14,17,24,25,33,37,41]
   outputs={};per_component={}
   for label,selected in [('baseline',baseline),('control',control)]:
    emitted=[];counts={}
    for component in ids:
     sid=str(component);k=oracle.Kernel(db,component);assert len(k.rows)==inputs['components'][sid]['observations']
     handle=selected['reports'][sid]['output_handle'];groups,roots=k.groups(handle);assert roots==selected['reports'][sid]['roots']
     assert all(r['node']['information_us']<=r['node']['arrival_us']<=decision for r in k.rows.values())
     assert baseline['states'][sid]['prefixes']==control['states'][sid]['prefixes']
     part=normalize(k.outputs(handle,reference,meta['config']['state'],'0080',decision));counts[sid]=dict(groups=len(groups),predictions=len(part),output_handle=handle);emitted.extend(part)
    emitted.sort(key=lambda p:p['track_id']);outputs[label]=emitted;per_component[label]=counts
    if label=='baseline':
     parity=compare(emitted,prediction['predictions'],oracle,True)
     save(out/'baseline-original-output-parity.json',dict(result=parity,all_original_event10_predictions_passed=True,ATOL=1e-8,RTOL=1e-8))
    save(out/(label+'-selected-outputs.json'),dict(sequence='0080',seed=1337,event=10,predictions=emitted,components=counts,decision_timestamp_us=decision,box_reference_timestamp_us=reference))
   result=compare(outputs['control'],outputs['baseline'],oracle,False)
  finally:db.close()
  assert identity(inputs['source_database']['path'])==inputs['source_stat_identity_before_after']
  for pin in contract['code'].values():assert ref(pin['path'])==pin
  assert ref(inputs['staged_database']['path'])==inputs['staged_database']
  save(out/'result.json',dict(at=datetime.datetime.now().astimezone().isoformat(),contract=contract_pin,authorization=ref(args.authorization),baseline_parity=ref(out/'baseline-original-output-parity.json'),comparison=result,per_component=per_component,original_ATOL_RTOL=[1e-8,1e-8],original_fresh_history_and_output_functions_used=True,new_search_model_or_GT_execution=False,original_search_control_reused_not_rerun=True,emitted9D_pair_local_only=True,GT_quality_full_online_or_formal_resource_or_F_H_I_K_A_K_acceptance=False,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu))
  save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=0,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu));print(json.dumps(dict(output=str(out/'result.json'),exit_code=0)))
 except BaseException as e:
  save(out/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),automatic_retry=False));save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=1,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu));raise
if __name__=='__main__':main()
