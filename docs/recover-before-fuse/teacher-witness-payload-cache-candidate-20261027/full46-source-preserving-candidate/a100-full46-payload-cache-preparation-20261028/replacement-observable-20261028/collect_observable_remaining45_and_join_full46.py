"""Collect a specifically submitted completed candidate, then join unchanged0087.

No dispatch, model computation, report header rewriting, or automatic retry.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,subprocess,sys
HERE=Path(__file__).resolve().parent.parent
OBSERVED=Path(__file__).resolve().parent
JOIN=HERE.parent/'source-aware-full46-join-preparation/join_three_source_bound_reports.py'
MANIFEST='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
BOOTSTRAP='00fbb3e282d8480b2b7cd99cbe97d8e00c260b0490093e262822857551e22707'
OVERLAY='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
BASE='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
PILOT=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-full0087-reference-complete-observation-20261028T0935')
PILOT_REPORT='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
PILOT_RECEIPT='be04f5b63d1cb8afdb8a89be5de33ac500c6be0436cba8d007e61a8b702b8873'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def ordinary(p):
 p=Path(p).absolute();assert not any(x.is_symlink() for x in (p,*p.parents));return p

def save(p,value):
 with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def validate_task_identity(submission,task):
 assert submission['source_sha256']==BOOTSTRAP and submission['overlay_sha256']==OVERLAY
 assert submission['manifest_sha256']==MANIFEST and submission['reuse0087_original_report_SHA']==PILOT_REPORT
 assert task.id==submission['task_id'] and str(task.status)=='completed'
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOTSTRAP
 params=task.get_parameters()
 assert params['General/input_sha256']==BASE and params['General/candidate_overlay_sha256']==OVERLAY

def validate_terminal(data,orchestration,contract,task_id):
 expected=sorted(r['sequence_id'] for r in data['rows'] if r['sequence_id']!='0087')
 assert len(expected)==45 and len(set(expected))==45
 assert orchestration['errors']==[] and orchestration['completed_report_count']==45
 assert contract['task_id']==task_id and contract['input_manifest_sha256']==MANIFEST
 assert contract['candidate_overlay_SHA']==OVERLAY and contract['expected_sequences']==expected
 assert contract['new_report_count']==45 and contract['reused_sequence']=='0087'
 assert contract['reused_report_SHA']==PILOT_REPORT
 assert contract['reused_report_manifest_SHA']=='22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9'
 assert contract['report_headers_rewritten'] is False and contract['source_aware_full46_join_still_required'] is True
 assert contract['full46_accepted'] is False and contract['priority_training_admitted'] is False
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--submission',type=Path);ap.add_argument('--submission-sha256')
 ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args();assert not sys.flags.optimize
 out=ordinary(a.output);assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse');out.mkdir(exist_ok=False)
 assert sha(OBSERVED/'a100_payload_cache_remaining45_bootstrap_observable.py')==BOOTSTRAP
 assert sha(HERE/'candidate-source-overlay.tar')==OVERLAY
 # Each source worker loads its actual pinned read_manifest and unchanged report loop.
 subprocess.run([sys.executable,str(JOIN),'--preflight-only','--output',str(out/'source-preflight')],check=True)
 data=json.loads((HERE/'entry/candidate-input-manifest.json').read_bytes());assert sha(HERE/'entry/candidate-input-manifest.json')==MANIFEST
 pilot_report=PILOT/'readback/output/independent-targets.json';pilot_receipt=PILOT/'complete-pilot0087-readback.json'
 assert sha(pilot_report)==PILOT_REPORT and sha(pilot_receipt)==PILOT_RECEIPT
 if a.preflight_only:
  save(out/'preflight.json',dict(source_preflight_passed=True,original0087_report_and_collection_receipt_SHA_equal=True,
   expected_new_sequences=45,reused0087_unchanged=True,ClearML_contacted=False,numeric_executed=False,
   full46_accepted=False,priority_training_admitted=False));return
 assert a.submission and a.submission_sha256 and sha(ordinary(a.submission))==a.submission_sha256
 submission=json.loads(a.submission.read_bytes())
 import requests
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.get_task(task_id=submission['task_id']);task.reload();validate_task_identity(submission,task)
 artifacts=dict(task.artifacts);session=Session();downloads={}
 def fetch(name):
  assert name in artifacts and Path(name).name==name
  artifact=artifacts[name];assert artifact.url.startswith('http://10.100.34.118:8081/')
  dest=out/(name+'.artifact');h=hashlib.sha256();count=0
  with requests.get(artifact.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,
    allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with dest.open('xb') as f:
    for block in iter(lambda:response.raw.read(4*1024**2),b''):
     count+=len(block);h.update(block);f.write(block)
  assert count==artifact.size and h.hexdigest()==artifact.hash and sha(dest)==artifact.hash
  downloads[name]=dict(path=str(dest),bytes=count,sha256=h.hexdigest());return json.loads(dest.read_bytes())
 orchestration=fetch('orchestration');contract=fetch('candidate-source-execution-contract')
 expected=validate_terminal(data,orchestration,contract,task.id)
 available=sorted(n.removeprefix('independent-targets-') for n in artifacts if n.startswith('independent-targets-'))
 assert available==expected
 index=fetch('report-index');assert sorted(r['sequence_id'] for r in index['reports'])==expected
 admission=fetch('resource-admission');assert admission['resource_admission_passed'] and admission['input_manifest_sha256']==MANIFEST
 assert admission['CUDA_disabled'] and admission['parallel_sequences']==4
 reports=[]
 for sid in expected:
  execution=fetch('execution-'+sid);assert execution['sequence']==sid and execution['failure'] is None
  report=fetch('independent-targets-'+sid);assert report['sequence_id']==sid
  indexrow=next(r for r in index['reports'] if r['sequence_id']==sid)
  assert indexrow['path']==sid+'/independent-targets.json' and indexrow['sha256']==downloads['independent-targets-'+sid]['sha256']
  reports.append(dict(sequence_id=sid,path=downloads['independent-targets-'+sid]['path'],sha256=downloads['independent-targets-'+sid]['sha256']))
 # Run all30 original per-report assertions under the actual A100 source family.
 group=out/'new45-report-index.json';save(group,reports);checked=out/'new45-original-source-check.json'
 subprocess.run([sys.executable,str(JOIN),'--worker','a100_payload_cache','--source',str(HERE/'entry'),
  '--records',str(group),'--worker-output',str(checked)],check=True)
 source_check=json.loads(checked.read_bytes());assert source_check['all_original_per_report_assertions_preserved']==30
 assert source_check['subset']['sequences']==expected
 task.reload();validate_task_identity(submission,task)
 for name,spec in downloads.items():
  assert task.artifacts[name].hash==spec['sha256'] and task.artifacts[name].size==spec['bytes'] and sha(spec['path'])==spec['sha256']
 assert sha(a.submission)==a.submission_sha256
 receipt=out/'terminal-remaining45-collection.json'
 proof=dict(kind='teacher3407_A100_payload_cache_remaining45_terminal_collection_v1',at=datetime.datetime.now().astimezone().isoformat(),
  task_id=task.id,task_status_snapshot='completed',task_source_sha256=BOOTSTRAP,source_overlay_sha256=OVERLAY,
  manifest_sha256=MANIFEST,submission_path=str(ordinary(a.submission)),submission_sha256=a.submission_sha256,
  all_downloaded_SHA_read_back=True,downloaded_artifacts=downloads,available_registered_sequences=available,
  orchestration=orchestration,source_execution_contract=contract,source_check=source_check,
  numeric_reexecuted=False,task_mutated=False,report_headers_rewritten=False,full46_accepted=False,priority_training_admitted=False)
 save(receipt,proof)
 rows=[dict(**r,protocol='a100_payload_cache',collection_receipt_path=str(receipt),collection_receipt_sha256=sha(receipt)) for r in reports]
 rows.append(dict(sequence_id='0087',path=str(pilot_report),sha256=PILOT_REPORT,protocol='restored112_payload_cache',
  collection_receipt_path=str(pilot_receipt),collection_receipt_sha256=PILOT_RECEIPT))
 complete=out/'source-aware46-index.json';save(complete,dict(reports=rows))
 subprocess.run([sys.executable,str(JOIN),'--index',str(complete),'--index-sha256',sha(complete),
  '--output',str(out/'full46-source-bound-join')],check=True)
 print('All46 source-bound numerical reports joined; broader teacher causal/training gates remain.')

if __name__=='__main__':main()
