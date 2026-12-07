"""Local byte/report checks on downloaded Linux evidence; no numeric oracle."""
from pathlib import Path,PurePosixPath
import json
from preserve_registered_and_logs import verify_ref,ref


def independently_compare_downloaded(snapshot,paired,qualified_report):
 artifacts=snapshot['artifacts']
 def artifact(name):
  value=artifacts[name];verify_ref(value);return value
 def load(name):return json.loads(Path(artifact(name)['path']).read_bytes())
 def name_for(path):
  name=PurePosixPath(path).name
  assert name and name not in ('.','..') and '/' not in name and '\\' not in name
  return 'pair-'+name.replace('.','-')
 evidence_names=set()
 for source in paired['evidence']:
  name=name_for(source['path']);assert name not in evidence_names
  evidence_names.add(name);downloaded=artifact(name)
  assert downloaded['bytes']==source['bytes'] and downloaded['sha256']==source['sha256'],(name,'paired evidence missing/mismatched')
 actual_ref=qualified_report['actual_run_mixed_report']
 matches=[v for v in artifacts.values() if v['bytes']==actual_ref['bytes'] and v['sha256']==actual_ref['sha256']]
 assert matches,'Actual run_mixed report absent from complete downloads'
 actual=json.loads(verify_ref(matches[0]).read_bytes())
 results={};digest_names=[]
 for phase in ('numeric','trajectory'):
  references=[artifact('pair-'+arm+'-'+phase+'-label-digests-bin') for arm in ('baseline','candidate')]
  for value in references:assert value['bytes']==17307*32
  with Path(references[0]['path']).open('rb') as before,Path(references[1]['path']).open('rb') as after:
   for index in range(17307):
    x,y=before.read(32),after.read(32)
    assert len(x)==len(y)==32 and x==y,(phase,index,'downloaded label digest bytes differ')
   assert before.read(1)==after.read(1)==b''
  summaries=[]
  for arm,reference in zip(('baseline','candidate'),references):
   name='pair-'+arm+'-'+phase+'-result-json';result=load(name)
   assert name in evidence_names
   assert result['phase']==phase and result['mode']==arm and result['events']==20 and result['labels']==17307
   assert result['per_label_digest_bytes']==17307*32 and result['per_label_digest_sha256']==reference['sha256']
   summary=result['frozen_result'];assert summary['atol']==summary['rtol']==1e-8
   summaries.append({k:v for k,v in summary.items() if k!='elapsed_seconds'})
   digest_name='pair-'+arm+'-'+phase+'-label-digests-bin';assert digest_name in evidence_names;digest_names.append(digest_name)
  assert summaries[0]==summaries[1],(phase,'downloaded frozen summaries differ')
  assert {k:v for k,v in actual[phase].items() if k!='elapsed_seconds'}==summaries[0],(phase,'actual run_mixed differs from paired frozen summary')
  proof=paired['phases'][phase]
  assert proof['events']==20 and proof['labels']==17307
  assert proof['all_label_result_digests_byte_equal'] and proof['all_frozen_summary_values_equal_except_elapsed']
  results[phase]=dict(events=20,labels=17307,digest_bytes=17307*32,baseline_digest=references[0],candidate_digest=references[1],
                      direct_label_bytes_equal=True,frozen_summaries_equal_except_elapsed=True,
                      actual_run_mixed_matches_both_summaries_except_elapsed=True)
 return dict(kind='teacher3407_linux_downloaded_bytes_and_report_comparison_v1',checker=ref(__file__),
             all_paired_evidence_found_and_SHA_equal=True,paired_evidence_count=len(evidence_names),
             four_label_digest_files_directly_compared=True,digest_file_count=len(digest_names),
             actual_run_mixed_report_matches_paired_summaries=True,actual_run_mixed_report=matches[0],
             phases=results,all_passed=True,numeric_oracle_executed=False,report_headers_rewritten=False)
