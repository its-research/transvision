"""Register one prepared source-bound entry; no remote or numerical calls."""
from pathlib import Path
import copy,datetime,hashlib,json
HERE=Path(__file__).resolve().parent;PLAN=HERE.parent
def ref(path):
 path=Path(path).resolve();b=path.read_bytes();return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def checked(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def save(path,value):
 with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
ready=json.loads((HERE/'single-ready-portable-full-entry.json').read_bytes());assert len(ready['preparations'])==1 and len(ready['cross_sequence_rejections'])==8
pin=ready['preparations'][0];prep=checked(pin);assert prep['sequence']=='0068' and (prep['events'],prep['factor_rows'])==(152,7186)
assert prep['stage_or_execution_attempts']==0 and prep['source_archive_rank']==1 and prep['serial_predecessor']=='0082'
for key in ('contract','manifest','controller','collector','runner','preflight','source_controls','once_controls','actual_storage_guards','collector_identity_controls'):checked_pin=prep[key];assert ref(checked_pin['path'])==checked_pin
assert checked(prep['source_controls'])['passed']==44
assert checked(prep['once_controls'])['passed']==28
assert checked(prep['collector_identity_controls'])['passed']==7
storage=checked(prep['actual_storage_collection']);assert storage['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and not storage['new_numerical_acceptance']
assert prep['same_once_slot'] in checked(prep['human_series_authority'])['slots']
for name in ('stage-local-once-request.json','preflight-local-once-request.json','numeric-local-once-request.json'):assert not (Path(pin['path']).parent/name).exists()
op_path=PLAN/'operating-plan-current.json';raw=op_path.read_bytes();op=json.loads(raw);t=op['current_snapshot']['teacher1337'];q=next(x for x in op['operating_queue'] if x['id']=='teacher1337_remaining36')
assert t['full_sequences']==15 and t['remaining']==31 and t['current_active_sequence_attempt']['sequence']=='0016'
before=t['unused_complete_entry_current_index'];old=checked(before);assert len(old['unused_full_entry_preparations'])==old['prepared_count']==old['unused_complete_entry_count']==16
assert old['serial_tail'][-1]=='0082' and not any(x['sequence']=='0068' for x in old['unused_full_entry_preparations'])
new=copy.deepcopy(old);new['unused_full_entry_preparations'].append(dict(sequence='0068',complete_preparation=pin,events=152,factor_rows=7186,stage_bytes=prep['stage_bytes'],stage_files=23,decoded_identity_bytes=prep['physical_file_identity_bytes'],physical_transport_cap_bytes=prep['physical_file_identity_bytes'],prepared_only=True,attempts=0,source_format=prep['source_receipt_format']))
now=datetime.datetime.now().astimezone().isoformat();new.update(at=now,previous_index=before,prepared_count=17,unused_complete_entry_count=17,newly_prepared_sources=ready['preparations'],serial_tail=old['serial_tail']+['0068'],latest_local_rank1_portable_source_controls=ref(HERE/'single-ready-portable-full-entry.json'),new_source_transfer_or_numerical_calls=0,new_qualified_sequences=0,numeric_oracles_executed=False)
path=HERE/'current-seventeen-unused-full-entry-index.json';save(path,new);(HERE/'operating-plan-before-registering0068.json').write_bytes(raw)
for key,value in list(q.items()):
 if value==before:q[key]=ref(path)
t['unused_complete_entry_current_index']=ref(path);t['sequence0068_complete_entry_preparation']=pin;q['sequence0068_preparation']=pin
assert q['new_serial_tail_after0004']==['0022','0035','0050','0082'];q['new_serial_tail_after0004'].append('0068')
op['evidence_refs']['teacher1337_0068_portable_full_entry']=ref(HERE/'single-ready-portable-full-entry.json');op['evidence_refs']['teacher1337_current_seventeen_unused_full_entries']=ref(path);op['at']=now
op_path.write_text(json.dumps(op,ensure_ascii=False,indent=2)+'\n')
step=dict(at=now,kind='bounded_goal_step_evidence_v1',classification='progress',previous_goal_turn_classification='progress',reason='Newly qualified0068 storage now supports complete152event7186factor source-bound held numerical entry;44source controls28once guards9storage guards7collector identity and8cross-sequence rejections pass; full six-oracle mathematics and original tolerances unchanged. Live0016 and0001 original exit waits confirmed.',new_evidence=[ref(HERE/'single-ready-portable-full-entry.json'),ref(path),ref(HERE/'preparation-source-lineage.json')],current_live_evidence=[],new_numeric_acceptance=False,new_numeric_run_started=False,new_source_transfer_started=False,new_qualified_sequences=0,goal_complete=False,original_wait_handles_confirmed_live=[45681,76934],actual_remote_or_model_or_numerical_calls=0)
save(HERE/'bounded-step.json',step)
print(json.dumps(dict(prepared_unused=17,added='0068',events=152,factor_rows=7186,stage_files=23,stage_bytes=prep['stage_bytes'],next_numeric_remains='0025 after0016 complete',source_transfer=False,numeric_execution=False)))
