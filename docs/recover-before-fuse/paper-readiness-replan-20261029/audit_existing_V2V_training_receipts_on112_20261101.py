"""Reconcile existing three native training receipts, never train or run a model."""
from pathlib import Path
import json,subprocess,shlex
P=Path(__file__).absolute().parent
registry=json.loads((P/'BC-six-model-reuse-and-claim-boundaries-20261031/current-six-model-registry-and-limits.json').read_bytes())
expected=[r for r in registry['current_models'] if r['dataset']=='v2v4real']
remote=r'''
from pathlib import Path
import sys,json,hashlib,math,datetime
p=json.load(sys.stdin);base=Path('/home/lbin/rbf-independent-native-20261011')
def sha(q):
 h=hashlib.sha256();before=q.stat()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 after=q.stat();assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 return h.hexdigest()
rows=[]
def phase(x):
 heads=x['head_macro_means'];assert set(heads)=={'cross_source','temporal'}
 assert x['supervised_rows']==sum(r['supervised_rows'] for r in x['sequences'])
 for head in heads:
  values=[]
  for seq in x['sequences']:
   r=seq[head];assert type(r['samples']) is int and r['samples']>=0 and math.isfinite(r['loss_sum'])
   if r['samples']:values.append(r['loss_sum']/r['samples'])
  assert len(values)==x['informative_sequences'][head] and values
  mean=sum(values)/len(values);assert math.isclose(mean,heads[head],abs_tol=1e-8,rel_tol=1e-8)
 assert math.isclose(sum(heads.values()),x['selection_score'],abs_tol=1e-8,rel_tol=1e-8)
 assert {r['rank'] for r in x['rank_coverage']}==set(range(8))
 assert sum(r['local_rows'] for r in x['rank_coverage'])==x['supervised_rows']
 return dict(head_macro_means=heads,informative_sequences=x['informative_sequences'],supervised_rows=x['supervised_rows'],optimizer_steps=x['optimizer_steps'])
for original in p['models']:
 seed=original['seed'];candidates=list(base.glob('seed'+str(seed)+'-input-*/checkpoint-*'));assert len(candidates)==1
 T=candidates[0]/'training';ckpath=T/'final/checkpoint.json';ck=json.loads(ckpath.read_bytes())
 assert sha(ckpath)==original['current_checkpoint']['sha256']
 assert sha(T/'final/weights.pt')==original['current_weights']['sha256']
 assert ck['model_sha256']==original['model_sha256']
 planpath=T/'plan-before-updates.json';receiptpath=T/'receipt.json';selectpath=T/'selection/selected-epoch.json'
 plan=json.loads(planpath.read_bytes());receipt=json.loads(receiptpath.read_bytes());selected=json.loads(selectpath.read_bytes())
 assert receipt['completed'] is True and receipt['checkpoint_sha256']==sha(ckpath) and receipt['weights_sha256']==sha(T/'final/weights.pt')
 assert plan['objective']=='sum_of_named_cross_source_and_temporal_global_mean_partial_label_surrogates'
 assert plan['row_order']=='chronological_within_sequence_strided_global_batches_no_padding_no_drop'
 assert plan['checkpoint_selection']=='minimum_sum_of_two_head_train_holdout_sequence_macro_means_then_earliest_epoch'
 assert plan['official_test_labels_read'] is False and selected['official_test_read'] is False
 assert ck['validation_or_test_selection'] is False
 assert ck['exact_joint_nll'] is False and ck['local_partial_label_objective'] is True
 fit=set(plan['fit_sequences']);hold=set(plan['holdout_sequences']);assert len(fit)==28 and len(hold)==4 and not fit&hold
 history=selected['history'];assert [r['epoch'] for r in history]==list(range(1,11))
 scores=[]
 for record in history:
  assert {r['sequence_id'] for r in record['fit']['sequences']}==fit
  assert {r['sequence_id'] for r in record['holdout']['sequences']}==hold
  phase(record['fit']);phase(record['holdout'])
  assert record['holdout']['optimizer_steps']==0
  scores.append(dict(epoch=record['epoch'],score=record['holdout']['selection_score']))
 earliest=min(scores,key=lambda r:(r['score'],r['epoch']))['epoch']
 assert earliest==selected['selected_epoch']==ck['selected_epoch']==receipt['selected_epoch']
 epochs=sorted((T/'final').glob('epoch-*.json'));assert len(epochs)==earliest
 final=[];all_sequences=fit|hold
 for i,q in enumerate(epochs,1):
  record=json.loads(q.read_bytes());assert record['epoch']==i
  assert {r['sequence_id'] for r in record['fit']['sequences']}==all_sequences
  detail=phase(record['fit'])
  assert {r['model_sha256'] for r in record['fit']['rank_coverage']}=={record['model_sha256']}
  final.append(dict(epoch=i,**detail,source=dict(path=str(q),bytes=q.stat().st_size,sha256=sha(q))))
 assert json.loads(epochs[-1].read_bytes())['model_sha256']==ck['model_sha256']
 rows.append(dict(seed=seed,current_checkpoint_sha256=sha(ckpath),current_weights_sha256=sha(T/'final/weights.pt'),model_sha256=ck['model_sha256'],selected_epoch=earliest,original10epoch_selection_scores=scores,selection_fit_sequence_count=28,selection_holdout_sequence_count=4,refit_sequence_count=32,refit_epochs=final,original_receipt_source=dict(path=str(receiptpath),bytes=receiptpath.stat().st_size,sha256=sha(receiptpath)),original_plan_source=dict(path=str(planpath),bytes=planpath.stat().st_size,sha256=sha(planpath)),original_selection_source=dict(path=str(selectpath),bytes=selectpath.stat().st_size,sha256=sha(selectpath)),recorded_row_order=plan['row_order'],objective=plan['objective'],strict_pipeline_isolated_selection=ck['strict_pipeline_isolated_selection'],metadata_supervision_and_selection_consistency_passed=True,actual_training_rows_recomputed=False,new_forward_or_training=False))
result=dict(at=datetime.datetime.now().astimezone().isoformat(),models=rows,all_three_existing_weight_and_checkpoint_bytes_match_registry=True,all_three_named_loss_metadata_and_earliest_holdout_selection_consistent=True,original_semantic_ATOL_RTOL_for_metadata_recomputation=[1e-8,1e-8],source_row_causal_order_not_recomputed_from_raw_inputs=True,full_C_accepted=False,full_A_K_complete=False,new_training_or_model_or_teacher_execution=False,Mac_computation=False)
raw=(json.dumps(result,indent=2)+'\n').encode();out=base/'three-existing-native-training-receipt-reconciliation-20261101.json';assert not out.exists();out.write_bytes(raw)
print(json.dumps(dict(result=result,proof_remote_path=str(out),proof_bytes=len(raw),proof_sha256=hashlib.sha256(raw).hexdigest())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(models=expected)),capture_output=True,text=True,timeout=45)
with (P/'V2V-existing-native-training-receipts-execution-20261101.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
proof=json.loads(r.stdout)
with (P/'V2V-existing-native-training-receipts-on112-20261101.json').open('x') as f:json.dump(proof,f,indent=2)
print(json.dumps(dict(proof_remote_path=proof['proof_remote_path'],proof_sha256=proof['proof_sha256'],models=[dict(seed=r['seed'],selected_epoch=r['selected_epoch'],last_refit_heads=r['refit_epochs'][-1]['head_macro_means'],refit_sequence_count=r['refit_sequence_count']) for r in proof['result']['models']],full_C_accepted=False,new_training_or_forward=False)))
