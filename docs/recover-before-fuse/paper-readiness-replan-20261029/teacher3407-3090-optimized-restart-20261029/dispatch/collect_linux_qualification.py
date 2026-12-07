"""Read back every registered qualification artifact and complete logs; no mutation."""
from pathlib import Path
import argparse,json,hashlib
from dispatch_once import validate_release,read,atomic,P,IMAGE,BASE_SHA
from preserve_registered_and_logs import preserve,ref,verify_ref
from qualification_artifact_checks import independently_compare_downloaded


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--release',type=Path,default=P/'release.json');a=parser.parse_args()
 release=validate_release(a.release);state=read(P/'qualify-state.json')
 assert state['release_sha256']==ref(a.release)['sha256'] and state['task_id']
 receipt_path=Path(release['linux_qualification']['receipt_path']);assert not receipt_path.exists()
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.get_task(task_id=state['task_id']);task.reload();assert str(task.status)=='completed'
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==release['bootstrap']['sha256']
 assert task.data.to_dict()['container']['image']==IMAGE
 params=task.get_parameters();assert params['General/mode']=='linux_full0087_qualification'
 assert params['General/input_sha256']==BASE_SHA and params['General/optimized_overlay_sha256']==release['optimized_overlay']['sha256']
 session=Session()
 def api(service,action,payload):
  response=session.send_request(service,action,json=payload);response.raise_for_status();body=response.json();assert body['meta']['result_code']==200;return body['data']
 out=receipt_path.parent/'linux-qualification-artifacts'
 snapshot=preserve(task,api,session,out,'linux_qualification',release['bootstrap']['sha256'],IMAGE)
 assert not snapshot['added_during_snapshot']
 key=release['linux_qualification']['artifact_key'];report_ref=snapshot['artifacts'][key];report=read(verify_ref(report_ref))
 assert report['kind']=='teacher3407_full0087_linux_paired_qualification_v1'
 assert report['task_id']==task.id and report['passed'] and report['paired_digest_and_reports_exact']
 assert report['frozen_image']==IMAGE and report['candidate_manifest_sha256']==release['candidate_manifest']['sha256']
 assert report['candidate_overlay_sha256']==release['optimized_overlay']['sha256']
 assert report['local_pair_prerequisite_sha256']==release['local_pair_acceptance']['sha256']
 assert report['events']==20 and report['labels']==17307 and report['semantic_ATOL_RTOL']==[1e-8,1e-8]
 assert report['actual_run_mixed_entry_qualified'] and report['factor_rows']==442 and report['factor_ATOL_RTOL']==[1e-4,1e-4]
 actual=report['actual_run_mixed_report']
 assert any(v['sha256']==actual['sha256'] and v['bytes']==actual['bytes'] for v in snapshot['artifacts'].values()),'Actual production entry report not fully read back'
 assert report['numerical_attempt_count']==1 and not report['scientific_full46_qualified']
 paired_refs=[v for v in snapshot['artifacts'].values() if v['sha256']==report['paired_readback_sha256']]
 assert len(paired_refs)==1
 paired=read(verify_ref(paired_refs[0]));assert paired['source_bound_local_optimization_control_qualified']
 assert paired['all_control_artifacts_fully_SHA_verified'] and paired['all_seven_source_members_fully_SHA_verified']
 assert paired['semantic_ATOL_RTOL']==[1e-8,1e-8]
 for phase in ('numeric','trajectory'):
  row=paired['phases'][phase];assert row['events']==20 and row['labels']==17307
  assert row['all_label_result_digests_byte_equal'] and row['all_frozen_summary_values_equal_except_elapsed']
 assert 0<paired['two_phase_candidate_wall_seconds']<paired['two_phase_baseline_wall_seconds'],'Linux end-to-end improvement not proven'
 local_check=independently_compare_downloaded(snapshot,paired,report)
 local_check_path=receipt_path.parent/'linux-local-downloaded-evidence-check.json'
 assert not local_check_path.exists();atomic(local_check_path,local_check)
 # All registered files were independently read back. References in Linux report
 # remain provenance labels; no host path remapping or report-header rewriting.
 proof=dict(kind='teacher3407_linux_qualification_complete_readback_v1',task_id=task.id,
   release_sha256=state['release_sha256'],snapshot=ref(out/'snapshot-complete.json'),qualified_report=report_ref,
   paired_readback_sha256=report['paired_readback_sha256'],all_registered_artifacts_SHA_read_back=True,
   all_qualification_checks_passed=True,Linux_end_to_end_candidate_faster_observed=True,
   local_evidence_consistency_verified=True,local_evidence_check=ref(local_check_path),
   four_label_digest_files_directly_compared=True,all_paired_evidence_found_and_SHA_equal=True,
   actual_run_mixed_report_matches_paired_summaries=True,
   total_baseline_wall_seconds=paired['two_phase_baseline_wall_seconds'],total_candidate_wall_seconds=paired['two_phase_candidate_wall_seconds'],
   same_resource_three_repeat_cost_proof=False,scientific_full46_qualified=False,task_mutated=False)
 atomic(receipt_path,proof)
 print(json.dumps(dict(receipt=ref(receipt_path),old_task_stopped=False,new_full_task_started=False)))
if __name__=='__main__':main()
