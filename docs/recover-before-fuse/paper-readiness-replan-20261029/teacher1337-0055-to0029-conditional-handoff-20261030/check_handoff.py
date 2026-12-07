"""Read-only predecessor evidence gate. Does not stage, launch or authorize tasks."""
from pathlib import Path
import argparse,hashlib,json,datetime
P=Path(__file__).resolve().parent.parent
C55=P/'teacher1337-sequence0055-complete-numeric-preparation-20261030'
C29=P/'teacher1337-sequence0029-complete-numeric-preparation-20261030'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(proof,observation,approval,report,contract_sha):
 assert approval['approved'] is True and approval['direct_human_reply_received'] is True
 assert approval['question_item_id']=='call_a8ee1e123bc04b9eaa8a6d2108c4eee1/0'
 assert approval['sequence']=='0029' and approval['events']==178 and approval['factor_rows']==3351
 assert approval['stage_count']==approval['source_preflight_count']==approval['execution_count']==1
 assert approval['predecessor0055_terminal_and_complete_preservation_required'] is True
 assert observation['container_identity']['Id']==approval['predecessor0055_container_id']
 state=observation['state'];assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0
 assert proof['sequence']=='0055' and proof['seed']==1337 and proof['events']==199 and proof['factor_rows']==3123
 assert proof['actual_container_exit_code']==proof['actual_SSH_exit_code']==0
 assert proof['contract_SHA']==contract_sha==approval['predecessor0055_contract_SHA']
 for key in ['all_small_outputs_and_source_SHA_read_back','source_gzip_full_SHA_reread_on112','registered_original_archive_size_SHA_refreshed','all7_original_source_members_current_SHA_reread','original_six_numeric_oracles_passed','source_preserved']:assert proof[key] is True
 assert proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert proof['automatic_retry'] is False and proof['full46_accepted'] is False
 assert report['unchanged_six_oracles_complete'] is True and report['sequence_id']=='0055' and report['seed']==1337
 assert report['contract_sha256']==contract_sha
 return dict(predecessor_success_and_preservation_verified=True,next_sequence='0029',fresh112_resources_still_required=True,stage_permitted_without_fresh_resources=False,new_numeric_run_started=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--collection',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 ready=json.loads((Path(__file__).with_name('readiness.json')).read_text())
 assert digest(__file__)==ready['entry']['sha256']
 for pin in ready['frozen_inputs']:
  f=Path(pin['path']);assert f.stat().st_size==pin['bytes'] and digest(f)==pin['sha256']
 out=a.output.absolute();assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(p.is_symlink() for p in [out,*out.parents])
 proof_path=a.collection/'first0055-complete-source-target-factor-readback.json'
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),remote_calls=0,task_mutations=0)
 if not proof_path.exists():result.update(state='predecessor_complete_receipt_absent_wait',handoff_admitted=False)
 else:
  raw=json.loads((a.collection/'SSH-observation.json').read_text());assert raw['actual_SSH_exit_code']==0;obs=json.loads(raw['stdout'])
  proof=json.loads(proof_path.read_text());report=Path(proof['target_report']);assert report.resolve().is_relative_to((a.collection/'readback').resolve());assert digest(report)==proof['target_report_SHA']
  pins=json.loads((a.collection/'all-small-files-SHA-readback.json').read_text())
  for name,pin in pins.items():
   rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts;f=a.collection/'readback'/rel
   assert f.stat().st_size==pin['bytes'] and digest(f)==pin['sha256']
  result.update(validate(proof,obs,json.loads((C29/'direct-human-conditional-first0029-once-approval.json').read_text()),json.loads(report.read_text()),digest(C55/'first0055-complete-cache-candidate-contract.json')),state='predecessor_evidence_passed_fresh_resources_pending',handoff_admitted=False)
 with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
