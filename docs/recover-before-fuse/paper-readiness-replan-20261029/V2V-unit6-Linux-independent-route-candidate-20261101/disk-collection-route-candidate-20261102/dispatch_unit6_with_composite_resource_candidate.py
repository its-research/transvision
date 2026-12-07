"""Linux-only adapter for the unchanged, already-authorized production once.

The supplemental measurement needs its own explicit grant. This adapter never
creates that grant or claims that the supplemental Task has the old probe hash.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys

B=Path('/Volumes/Data/test/recover-before-fuse')
U=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030'
HERE=Path(__file__).resolve().parent
PINS={
 'composite_resource_source_gate_candidate.py':'a706efb97dd6c90de693170fa4f03c4fa3e7451ee43ff4b6e3db86622a5e58f8',
 'collect_composite_resource_candidate.py':'19f23bfa175bcc9017fbf98f82c039be26c0fe48015324348ca412bebdbdf828',
}
DISPATCH_SHA='287ad2f0fc08b56c0e118b132cf8d1b4c1710f1fe7691bf44613e78832e96e95'
SUPPLEMENT_SHA='8aecfecc56fdb61e8c396243293ac860372ce2113d2e8d63a0ec857d920bd520'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def source_checks():
 assert sys.platform=='linux' and not sys.flags.optimize
 for name,pin in PINS.items():assert sha(HERE/name)==pin
 path=U/'dispatch_unit6_once.py';assert sha(path)==DISPATCH_SHA
 sys.path[:0]=[str(HERE),str(U)]
 spec=importlib.util.spec_from_file_location('unchanged_original_unit6_dispatch',path)
 old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 old.authority();old.original_predecessor()
 assert not (U/'production-execution-once.json').exists()
 assert not (U/'unit6-submission.json').exists()
 return old

def measurement_authority(grant,submission,output):
 assert grant['approved'] is True and grant['explicit_user_approval_reference']
 assert grant['scope']=='V2V-unit6-full-input-supplement-and-final-original-probe-once'
 assert grant['source_sha256']==submission['source_sha256']==SUPPLEMENT_SHA
 assert grant['task_id']==submission['task_id']
 assert type(grant['attempts']) is int and grant['attempts']==1 and grant['automatic_retry'] is False
 assert grant['original_probe_records_or_maximum_attempts_modified'] is False
 assert Path(grant['resource_readback_output'])==output

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-check-only',action='store_true');ap.add_argument('--execute-authorized-once',action='store_true');ap.add_argument('--measurement-authority',type=Path);ap.add_argument('--composite-submission',type=Path);ap.add_argument('--resource-readback-output',type=Path);a=ap.parse_args()
 old=source_checks()
 if a.source_check_only:
  assert not a.execute_authorized_once
  print(json.dumps(dict(original_authority_predecessor_and_sources_passed=True,Task_or_HTTP_contacted=False,production_attempt_consumed=False)));return
 assert a.execute_authorized_once and a.measurement_authority and a.composite_submission and a.resource_readback_output
 grant=json.loads(a.measurement_authority.read_bytes());submission=json.loads(a.composite_submission.read_bytes())
 output=a.resource_readback_output.absolute();measurement_authority(grant,submission,output)
 from collect_composite_resource_candidate import collect
 def actual_composite_fresh_probe(Task):
  # Collect validates the real outer source, registered bytes and original inner
  # source separately; no SDK objects or source identities are fabricated.
  result=collect(submission=submission,original_probe=U/'readonly_four_gpu_resources.py',original_collector=U/'collect_four_card_probe_once.py',manifest=HERE/'manifest.json',output=output)
  assert result['registered_and_saved_report_full_SHA_verified'] is True
  assert result['no_authorization_or_reservation_granted'] is True
  return result
 old.fresh_probe=actual_composite_fresh_probe
 before=sys.argv[:]
 try:
  sys.argv=[str(U/'dispatch_unit6_once.py'),'--stage','production','--execute-authorized-once']
  old.main()
 finally:sys.argv=before
if __name__=='__main__':main()
