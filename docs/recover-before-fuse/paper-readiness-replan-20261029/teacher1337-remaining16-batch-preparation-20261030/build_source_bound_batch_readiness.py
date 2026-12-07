"""Join existing source and storage contracts. Never stage or execute numerical work."""
from pathlib import Path
import hashlib,json,datetime
HERE=Path(__file__).resolve().parent;P=HERE.parent
SOURCE=P/'teacher1337-remaining18-frozen-plan-schedule-model-preparation-20261030T071304.json'
STORAGE=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/remaining17-source-bound-storage-preparation.json'

def ref(path):
 path=Path(path);data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def read_pin(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def build():
 source=json.loads(SOURCE.read_bytes());storage=json.loads(STORAGE.read_bytes())
 assert ref(STORAGE)['sha256']=='ae8c81deac1cc867ab056281352b918fb4d60a1b476dfd20d6e00bbefa2c072b'
 assert read_pin(storage['original_source_and_model_bindings'])==source
 assert source['full_semantic_ATOL_RTOL']==[1e-8,1e-8] and source['factor_ATOL_RTOL']==[1e-4,1e-4]
 qualified=read_pin(source['qualified_index'])
 ids={r['sequence'] for r in source['rows']};assert len(ids)==18
 entries={r['sequence']:r for r in storage['entries']};assert set(entries)==ids-{'0055'}
 rows=[]
 for original in source['rows']:
  sid=original['sequence']
  if sid in ('0055','0029'):continue
  row=entries[sid];assert row['database']==original['database']
  prep=read_pin(row['preparation']);receipt=read_pin(row['source_receipt'])
  assert receipt['actual_SSH_exit_code']==0 and receipt['registered_identity_before_and_after_passed']
  assert receipt['result']['all_selected_original_member_SHA_reread']
  assert prep['sequence']==sid and ref(row['entry']['path'])==row['entry']
  for pin in original['metadata'].values():assert ref(pin['path'])==pin
  assert original['seed']==1337 and original['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
  folder=Path(row['entry']['path']).parent;completed=folder/'complete-storage-qualified-followup.json'
  state='not_started'
  if completed.exists():
   c=json.loads(completed.read_bytes());assert c['sequence']==sid and c['all_schema_witness_key_order_and_original_witness_bytes_verified'];state='storage_fidelity_collected'
  elif (folder/'attempt-once/failure.json').exists():state='failed_preserve_no_retry'
  elif (folder/'launch.json').exists():state='existing_storage_attempt_not_a_numeric_attempt'
  rows.append(dict(sequence=sid,source_rank=row['source_rank'],source_task=original['source_task'],events=original['events'],factor_rows=original['factor_rows_required'],database=original['database'],event_schedule_SHA=original['events_sha256'],original_model_binding=original['model_binding'],original_configuration=original['configuration'],source_receipt=row['source_receipt'],storage_preparation=row['preparation'],storage_state=state,storage_complete_receipt=ref(completed) if completed.exists() else None,numeric_execution_authorized_by_this_document=False,complete_numeric_entry_prepared=False,new_attempt=False))
 assert len(rows)==16 and len({r['sequence'] for r in rows})==16
 output=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='teacher1337_remaining16_source_bound_batch_preparation_only_v1',source_preparation=ref(SOURCE),storage_manifest=ref(STORAGE),qualified_index=source['qualified_index'],excluded_existing_once_scopes=['0055','0029'],exclusion_reason='0055 approved first attempt already running;0029 separately conditionally approved. Neither may be duplicated by this prospective batch.',sequences=16,events=sum(r['events'] for r in rows),factor_rows=sum(r['factor_rows'] for r in rows),rows=rows,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],current_qualified_teacher_sequences=10,all46_qualified=False,large_original_database_SHA_not_recomputed_in_metadata_join=True,future_fresh_resource_full_input_and_source_SHA_required=True,each_numeric_attempt_must_keep_original_six_oracles=True,remaining_missing=['complete and independently collect per-sequence lossless storage','prepare and qualify per-sequence frozen numerical entry plus independent terminal collector','specific numerical/staging authority for16 new scopes','fresh112resource and original input/model admission before each actual attempt'],numeric_execution=False,source_transfer=False,task_changes=0,originals_deleted=False,entry=ref(Path(__file__)))
 out=HERE/'source-bound-batch-readiness.json'
 with out.open('x') as f:json.dump(output,f,indent=2);f.write('\n')
 print(json.dumps(dict(output=str(out),sequences=16,events=output['events'],factor_rows=output['factor_rows'],storage_collected=[r['sequence'] for r in rows if r['storage_state']=='storage_fidelity_collected'],numeric_execution=False)))
if __name__=='__main__':build()
