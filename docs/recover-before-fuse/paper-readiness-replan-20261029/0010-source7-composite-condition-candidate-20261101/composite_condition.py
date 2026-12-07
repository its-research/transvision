"""Read-only original failed0010 + completed factor repair source condition.

This proves the two actual attempts separately. It neither grants the amended
source transfer nor changes the original failed terminal state into success.
"""
from pathlib import Path
import hashlib,json,subprocess,importlib.util

OLD=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
REPAIR=Path('/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101')
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
FAILED='6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1'

def sha(path):
 raw=path.read_bytes();return hashlib.sha256(raw).hexdigest()

def prove():
 old=json.loads(subprocess.check_output(['docker','inspect',FAILED],text=True))[0]
 assert old['Id']==FAILED and old['Image']==IMAGE and old['RestartCount']==0
 assert old['State']['Status']=='exited' and old['State']['ExitCode']==1
 assert old['State']['OOMKilled'] is False and old['State']['Running'] is False
 assert old['State']['StartedAt']=='2026-10-31T17:27:37.328963459Z'
 assert old['State']['FinishedAt']=='2026-10-31T21:11:01.970633007Z'
 entry=REPAIR/'factor_only.py';assert sha(entry)=='ed6fb3ab26a711e06d279b553a2ac99d97b3f313700caaa11049369608211135'
 spec=importlib.util.spec_from_file_location('unchanged0010_factor_repair_source_only',entry)
 source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
 accept=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py')
 six=source.six_report_postconditions(OLD,accept)
 launch_path=REPAIR/'launch.json';assert sha(launch_path)=='14226e4f9948b5657437ac5cf936d64ab8688f48be48e45a81d81fe3c787776c'
 launch=json.loads(launch_path.read_bytes());assert launch['actual_docker_launch_exit_code']==0 and launch['original_failed_container']==FAILED
 fixed=json.loads(subprocess.check_output(['docker','inspect',launch['container_ID']],text=True))[0]
 assert fixed['Id']==launch['container_ID'] and fixed['Image']==IMAGE and fixed['RestartCount']==0
 assert fixed['State']['Status']=='exited' and fixed['State']['ExitCode']==0 and fixed['State']['OOMKilled'] is False
 assert '/repair/factor_only.py' in fixed['Args']
 v=REPAIR/'output/verification'
 pins={'original-factors.json':'b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b','terminal.json':'97560ed096b84d7b5724f7454322214ef6dff723cc393abff64fc42e21d75952','six-report-reuse-postconditions.json':'a1f631bf5818857451f6c702a27f3b380fbd2935df3308cab06df793d6c842be'}
 for name,pin in pins.items():assert sha(v/name)==pin
 report=json.loads((v/'original-factors.json').read_bytes());terminal=json.loads((v/'terminal.json').read_bytes())
 assert report['sequence']=='0010' and report['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
 assert report['original_database_SHA']=='1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678'
 assert report['factor_report']['rows']==2003 and report['factor_report']['atol']==report['factor_report']['rtol']==1e-4
 assert report['original_ATOL_RTOL']==[1e-4,1e-4]
 assert terminal['status']=='completed' and terminal['factor_rows']==2003
 assert terminal['original_container_still_failed'] is True and terminal['six_oracles_reexecuted'] is False
 assert terminal['original_seven_source_SHA_join_still_required'] is True and terminal['full_sequence_qualified'] is False
 return dict(original_failed_container=FAILED,original_exit_code=1,repair_container=fixed['Id'],repair_exit_code=0,unchanged_six_report_postconditions=six,original_factor_repair_source_and_reports_SHA=pins,factor_rows=2003,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],original_seven_source_transfer_requires_specific_amended_condition_reply=True,source_transfer_started=False,source_seven_SHA_passed=False,full_sequence_qualified=False,new_oracle_model_or_numeric_execution=False)
