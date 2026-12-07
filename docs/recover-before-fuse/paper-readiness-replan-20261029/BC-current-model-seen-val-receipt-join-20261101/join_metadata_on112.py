"""Read/transport metadata on Mac; existing model/seen-val receipt join on112.

Never loads weight tensors, row arrays, predictions or any numerical oracle.
This reuses original full-row qualification, not a new forward or G/H replay.
"""
from pathlib import Path
import base64,json,shlex,subprocess
P=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
REMOTE=r'''
import json,sys,hashlib,base64,datetime,copy
p=json.load(sys.stdin);files=p['files']
def read(key,pin=None):
 raw=base64.b64decode(files[key]['base64'],validate=True);h=hashlib.sha256(raw).hexdigest()
 if pin is not None:assert h==pin,(key,h,pin)
 return json.loads(raw),dict(path=files[key]['path'],bytes=len(raw),sha256=h)
registry,registry_pin=read('registry','44ee9ccaa7afdd2703e4bc5a458b4c51903e419cdb40c3cb486b38757fc69200')
models={r['seed']:r for r in registry['current_models'] if r['dataset']=='spd'};assert set(models)=={1337,2027,3407}
pins={1337:('308351dbe1e61182b95e1125adbbd07c4fa9e84966dfc4d183c55cf0baf95938','1881740a62d75fe742ab458ec2bd0c95da7a8edc30e782727c15b5af02a9d212',116663),2027:('36a387c8fc2be4c300f97d3f25a4464eca37529dc20fb3654e5ada0f4e9d25a3','90431fb9314e503ab806d996e0b7be3c8d82677f2a21542911b56b9393df6fa3',115173),3407:('35829d3c3c5ac861024d806ad7739f4ad243bbec3fc5bb44478a075d49849b0e','b3481ea6c4d596667204ccdcf41eda27374b20c03ceca804fa002886f6d5556f',114089)}
def check(seed,model,ck,byte,numeric,row,manifest,byte_pin,row_pin,manifest_pin):
 assert ck['seed']==seed and ck['dataset']=='spd' and ck['data_split']=='train'
 assert ck['model_sha256']==model['model_sha256'] and ck['weights']['sha256']==model['current_weight_member']['sha256']
 assert ck['paper_eligible'] is False and ck['exact_joint_nll'] is False and ck['local_partial_label_objective'] is True
 assert ck['validation_or_test_selection'] is False and ck['strict_pipeline_isolated_selection'] is True
 assert ck['selection']=='frozen_nested_selected_epoch_full_train_refit'
 assert byte['seed']==numeric['seed']==row['seed']==manifest['seed']==seed
 assert byte['rows']==numeric['rows']==pins[seed][2] and len(byte['sequences'])==len(numeric['sequences'])==21
 assert byte['all_cloud_output_bytes_independently_read'] is True and byte['all_original_seen_val_input_rows_exactly_once'] is True
 assert byte['weights_sha256']==numeric['weights_sha256']==ck['weights']['sha256']
 assert numeric['prediction_byte_proof_sha256']==byte_pin['sha256']
 assert byte['row_input_admission_sha256']==numeric['row_input_admission_sha256']==row_pin['sha256']
 assert byte['row_manifest_sha256']==row['row_manifest_sha256']==manifest_pin['sha256']
 assert row['checkpoint_sha256']==model['current_checkpoint']['sha256']
 assert row['full_original_seen_val_features_and_contexts_independently_accepted'] is True
 assert row['cache_manifest_sha256']==manifest['cache_manifest_sha256']
 assert row['original_schedule_sha256']==manifest['original_schedule_sha256']
 assert manifest['split']=='val' and manifest['candidate_protocol']=='rbf-all-class-top64-v1'
 assert manifest['frozen_cache_identity']==ck['frozen_cache_identity'] and manifest['row_protocol']==ck['row_protocol']
 assert manifest['all_empty_arrival_events_preserved'] is True and manifest['no_GT_or_dummy_supervision_fields'] is True
 assert numeric['full_independent_numeric_pass'] is True and numeric['numeric_failed_rows']==0
 assert numeric['atol']==numeric['rtol']==1e-4 and numeric['no_Torch_or_production_NN_imports'] is True and numeric['all_rows_without_GT_selection'] is True
 assert numeric['actual_recoverable_forest_replay_complete'] is False and numeric['full_online_RBF_accepted'] is False and numeric['paper_performance_complete'] is False
 per={r['sequence_id']:r for r in numeric['sequences']};rp={r['sequence_id']:r for r in row['sequences']};shards={r['sequence_id']:r for r in manifest['shards']}
 assert set(per)==set(rp)==set(shards)==set(byte['sequences']) and len(shards)==21
 for sid,r in shards.items():
  assert r['has_supervision_fields'] is False
  assert r['nodes']==rp[sid]['nodes']==per[sid]['rows']==byte['sequences'][sid]
  assert r['original_events']==rp[sid]['events'] and r['events_sha256']==rp[sid]['events_sha256'] and r['sha256']==rp[sid]['shard_sha256']
  assert per[sid]['numeric_failed_rows']==0
 assert sum(r['original_events'] for r in shards.values())==3316
 assert sum(r['nodes'] for r in shards.values())==pins[seed][2]
 for runtime in byte['runtime']:
  assert runtime['GT_read'] is False and runtime['optimizer_created'] is False and runtime['TF32_enabled'] is False
 return dict(seed=seed,model_sha256=model['model_sha256'],checkpoint_sha256=model['current_checkpoint']['sha256'],weight_sha256=ck['weights']['sha256'],row_instances=pins[seed][2],sequences=21,schedule_events=3316,original_forward_tolerance=[1e-4,1e-4],same_current_model_and_seen_val_input_receipts=True,paper_eligible=False,formal_G_H_runtime_accepted=False)
records=[];proofs={};controls=0
for seed,model in sorted(models.items()):
 prefix=str(seed)+'/'
 ck,cp=read(prefix+'checkpoint',model['current_checkpoint']['sha256'])
 byte,bp=read(prefix+'byte',pins[seed][0]);numeric,np=read(prefix+'numeric',pins[seed][1])
 row,rp=read(prefix+'row',byte['row_input_admission_sha256']);manifest,mp=read(prefix+'manifest',byte['row_manifest_sha256'])
 records.append(check(seed,model,ck,byte,numeric,row,manifest,bp,rp,mp));proofs[str(seed)]=dict(checkpoint=cp,byte=bp,numeric=np,row=rp,manifest=mp)
 for target,key,value in [('numeric','rtol',1e-3),('numeric','weights_sha256','wrong'),('manifest','split','train'),('row','checkpoint_sha256','wrong'),('checkpoint','validation_or_test_selection',True)]:
  docs=copy.deepcopy(dict(checkpoint=ck,byte=byte,numeric=numeric,row=row,manifest=manifest));docs[target][key]=value
  try:check(seed,model,docs['checkpoint'],docs['byte'],docs['numeric'],docs['row'],docs['manifest'],bp,rp,mp)
  except AssertionError:controls+=1
  else:raise AssertionError('invalid source mapping accepted')
assert controls==15 and sum(r['row_instances'] for r in records)==345925
result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='BC_current_SPD_models_to_original_seen_val_full_forward_receipts_v1',current_registry=registry_pin,records=records,source_metadata=proofs,existing_three_seed_row_instances=345925,unique_sequences=21,schedule_events_per_seed=3316,source_tamper_controls_rejected=controls,all_report_and_manifest_bytes_SHA_checked_on112=True,old_full_row_qualification_reused=True,new_forward_or_model_or_teacher_or_GT_execution=False,weight_tensor_or_array_or_database_loaded=False,new_formal_G_H_runtime_accepted=False,full_B_C_or_A_K_complete=False,Mac_SHA_or_numerical_work=False)
text=json.dumps(result,indent=2)+'\n';print(json.dumps(dict(report_text=text,report_bytes=len(text.encode()),report_sha256=hashlib.sha256(text.encode()).hexdigest())))
'''

if __name__=='__main__':
    sources={'registry':P.parent/'BC-six-model-reuse-and-claim-boundaries-20261031/current-six-model-registry-and-limits.json'}
    for seed in [1337,2027,3407]:
        prefix=str(seed)+'/'
        q=B/f'artifacts/rbf-matching-seen-val-joint-identity-full-independent-output-admission-v1-20261004/seed{seed}'
        row=B/f'artifacts/rbf-matching-seen-val-target-free-original-row-contexts-v1-20261004/seed{seed}'
        sources.update({prefix+'checkpoint':B/f'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed{seed}/checkpoint',prefix+'byte':q/'independent-byte-coverage.json',prefix+'numeric':q/'full-numeric/completion.json',prefix+'row':row/'independent-acceptance.json',prefix+'manifest':row/'manifest.json'})
    wire={'files':{name:dict(path=str(path),base64=base64.b64encode(path.read_bytes()).decode()) for name,path in sources.items()}}
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(wire),capture_output=True,text=True,timeout=90)
    with (P/'remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    with (P/'current-model-seen-val-existing-receipt-join.json').open('x') as f:f.write(result['report_text'])
    print(json.dumps({k:v for k,v in result.items() if k!='report_text'}))
