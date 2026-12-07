"""Metadata fixture controls run on112 only; never retrieve or accept real sources."""
from pathlib import Path
import json,shlex,subprocess
P=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,hashlib,tempfile,importlib.util,copy
assert sys.platform=='linux';p=json.load(sys.stdin);raw=p['source'].encode()
with tempfile.TemporaryDirectory(prefix='rbf-canonical-receipt-controls-') as temp:
 f=Path(temp)/'reader.py';f.write_bytes(raw);spec=importlib.util.spec_from_file_location('reader',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 row=p['plan']['rows'][0];inv=json.loads(p['inventory']);sequence='0022'
 expected=[dict(archive_member=n,bytes=r['bytes'],sha256=r['sha256']) for n,r in row['selected_members'].items() if n.startswith('rank-1/0022/')]
 grant=dict(approved=True,direct_human_reply_received=True,scope='teacher1337_future17_canonical_source_verify_only_once_per_rank',source_task=m.TASK,execution_count_per_rank=1,automatic_retry=False,payload_storage_allowed=False,numeric_execution_allowed=False,source_GET_only_on112=True,worker_SHA256=m.WORKER_SHA,controller_SHA256=m.CONTROLLER_SHA,rows=p['plan']['rows'])
 grant_text=json.dumps(grant);gsha=hashlib.sha256(grant_text.encode()).hexdigest()
 attempt={'rank':1,'automatic_retry':False,'authorization_SHA256':gsha,'code_SHA_on112':{'worker':m.WORKER_SHA,'controller':m.CONTROLLER_SHA,'authorization':gsha}}
 reg=dict(source_task=m.TASK,status='completed',**row['registered_artifact'],url='http://10.100.34.118:8081/synthetic-only',observed_at='synthetic-fixture-not-real-read')
 selected={n:{k:r[k] for k in ['bytes','sha256']} for n,r in row['selected_members'].items()}
 orig={'sequences':row['sequences'],'complete_archive_bytes':row['registered_artifact']['bytes'],'complete_archive_sha256':row['registered_artifact']['sha256'],'all_original_file_members_SHA_passed':len(inv['files']),'selected_members':[dict(name=n,**v) for n,v in selected.items()],'selected_payload_bytes':row['selected_bytes'],'source_archive_materialized':False,'selected_payload_materialized_on_sender':False,'numeric_execution':False,'source_deleted':False,'automatic_retry':False}
 proof={'original_frozen_producer_proof':orig,'canonical_registered_source_selected_stream_SHA_passed':True,'numeric_or_model_executed':False,'source_deleted':False,'receiver_payload_files_created':False,'source_archive_materialized':False,'source_protocol_final_join_still_required':True,'full_scoped_acceptance':False,'Mac_payload_currentness_verified':False,'independently_received_members':selected}
 stream={'source_task':m.TASK,'rank':1,'registration_before':reg,'numeric_execution':False,'full_scoped_acceptance':False,'no_payload_files_created':True,'source_protocol_final_join_still_required':True,'automatic_retry':False,'Mac_payload_currentness_verified':False,'proof':proof}
 complete={'source_task':m.TASK,'rank':1,'registered_artifact_before_after_unchanged':True,'before':reg,'after':copy.deepcopy(reg),'all_original_archive_and_member_SHA_verified':True,'final_source_protocol_join_still_required':True,'numeric_acceptance':False,'full_scoped_acceptance':False,'automatic_retry':False,'Mac_payload_currentness_verified':False}
 def envelope(s,c):
  text=json.dumps(s,indent=2)+'\n';c['saved_receipt_remote_SHA']={'saved_receipt_SHA_verified_on112':True,'bytes':len(text.encode()),'sha256':hashlib.sha256(text.encode()).hexdigest()};return text
 text=envelope(stream,complete)
 def verify(e,g,a,t,c,gt=grant_text):return m.validate_canonical_source7(sequence,e,inv,row,g,a,t,c,gt)
 result=verify(expected,grant,attempt,text,complete);assert result['all7_canonical_registered_source_SHA_verified'] and not result['local_Mac_original7_currentness_verified'];checks=['source_only_metadata_fixture_passes_without_Mac_copy_claim']
 def reject(name,change):
  v={'expected':copy.deepcopy(expected),'grant':copy.deepcopy(grant),'attempt':copy.deepcopy(attempt),'stream':copy.deepcopy(stream),'complete':copy.deepcopy(complete)};change(v);t=envelope(v['stream'],v['complete'])
  try:verify(v['expected'],v['grant'],v['attempt'],t,v['complete'])
  except (AssertionError,KeyError,ValueError,TypeError):checks.append(name)
  else:raise AssertionError(name)
 reject('reject_missing_original_member',lambda v:v['expected'].pop())
 reject('reject_original_member_SHA',lambda v:v['expected'][0].update(sha256='0'*64))
 reject('reject_nonhuman_grant',lambda v:v['grant'].update(direct_human_reply_received=False))
 reject('reject_unbound_grant_bytes',lambda v:v['grant'].update(extra='tamper'))
 reject('reject_other_attempt_rank',lambda v:v['attempt'].update(rank=3))
 reject('reject_worker_source_change',lambda v:v['attempt']['code_SHA_on112'].update(worker='0'*64))
 reject('reject_controller_source_change',lambda v:v['attempt']['code_SHA_on112'].update(controller='0'*64))
 reject('reject_changed_registry_after',lambda v:v['complete']['after'].update(sha256='0'*64))
 reject('reject_changed_source_task',lambda v:v['stream'].update(source_task='0'*32))
 reject('reject_missing_archive_member_checks',lambda v:v['stream']['proof']['original_frozen_producer_proof'].update(all_original_file_members_SHA_passed=0))
 reject('reject_registered_archive_SHA',lambda v:v['stream']['proof']['original_frozen_producer_proof'].update(complete_archive_sha256='0'*64))
 reject('reject_incomplete_received_members',lambda v:v['stream']['proof']['independently_received_members'].pop(next(iter(selected))))
 reject('reject_numeric_acceptance_escalation',lambda v:v['complete'].update(numeric_acceptance=True))
 reject('reject_full_scope_escalation',lambda v:v['stream'].update(full_scoped_acceptance=True))
 reject('reject_Mac_copy_currentness_escalation',lambda v:v['stream']['proof'].update(Mac_payload_currentness_verified=True))
 reject('reject_payload_storage',lambda v:v['stream'].update(no_payload_files_created=False))
 try:verify(expected,grant,attempt,text+' ',complete)
 except AssertionError:checks.append('reject_saved_receipt_byte_tampering')
 else:raise AssertionError('saved receipt changed')
 assert result['original_numeric_checks_still_required'] and result['lossless_original_to_compact_binding_still_required'] and result['current_registration_recheck_at_final_join_still_required'];checks.append('numeric_compaction_and_current_registration_gates_retained')
 assert result['priority_training_admitted'] is result['full46_accepted'] is result['full_scoped_acceptance'] is False;checks.append('reader_cannot_advance_scientific_or_training_acceptance')
 print(json.dumps(dict(bytes=len(raw),SHA256_computed_on112=hashlib.sha256(raw).hexdigest(),controls=checks,control_count=len(checks),all_controls_passed=True,synthetic_metadata_only=True,actual_source_GET=False,actual_source_receipt_created=False,Mac_numeric_or_SHA_work=False)))
'''
if __name__=='__main__':
 plan=json.loads(json.loads((P/'teacher1337-canonical-source-corrected17-plan-on112-20261101.json').read_text())['stdout'])
 payload={'source':(P/'check_canonical_source7_receipt_candidate.py').read_text(),'plan':plan,'inventory':Path(plan['rows'][0]['inventory_path']).read_text()}
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
 with (P/'canonical-source7-consumer-controls-on112-20261101.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
 assert r.returncode==0,r.stderr
 print(r.stdout)
