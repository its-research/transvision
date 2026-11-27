"""Per-sequence numerical stage helper; external full provenance admission required.
Not a standalone executor. Does not modify frozen collector or acceptor scope.
"""
import hashlib,json,inspect
from pathlib import Path
COLLECTOR='6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'
ACCEPTOR='12157ddf3ee7abb5d6f2f66843cbc431a5eabb267dbc276fd28ef76cab95bb67'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def run_sequence_checks(collector,acceptor,sequence,native,events,binding,expected_factors,origin,checkpoint,output,progress,oracle_context=None):
 assert sha(inspect.getfile(collector))==COLLECTOR and sha(inspect.getfile(acceptor))==ACCEPTOR
 assert binding['seed']==2027 and binding['GT_read'] is False and binding['test_read'] is False
 assert events and {e['sequence_id'] for e in events}=={sequence}
 assert sha(checkpoint)==binding['checkpoint_sha256']==binding['original_plan']['checkpoint']['sha256']
 native=Path(native);output=Path(output);assert not output.exists()
 receipt=json.loads((native/'receipt.json').read_bytes());info=receipt['databases'][sequence]
 database=collector.contained(native,info['path']);assert sha(database)==info['sha256']
 factors=collector.verify_factors(database,expected_factors,origin)
 assert factors['rows']==len(expected_factors) and factors['atol']==factors['rtol']==1e-4
 collector.assemble(events,{sequence:native},output,expected_events=len(events),expected_sequences=[sequence],fixture=False,binding=binding,progress=progress)
 assembled=json.loads((output/'receipt.json').read_bytes());dbinfo=assembled['databases'][sequence];db=collector.contained(output,dbinfo['path']);assert sha(db)==dbinfo['sha256']
 if oracle_context is None:
  driver,refs=acceptor.modules()
  admission=refs['cache203'].CacheAdmission(2027,checkpoint)
 else:
  driver,refs,admission=oracle_context
 assert refs['fresh'].ATOL==refs['fresh'].RTOL==1e-8
 assert admission.binding['final_model_sha256']==binding['final_model_sha256']
 result=driver.verify_sequence(db,dbinfo['sha256'],refs,admission,progress)
 assert result['targets']['events']==len(events)
 assert result['runtime_raw_cache203_context']['final_model_sha256']==binding['final_model_sha256']
 assert result['runtime_raw_cache203_context']['rows']==factors['rows']
 assert result['action']['capacity_undecided_counted_as_optimal'] is False
 assert sha(db)==dbinfo['sha256'] and sha(checkpoint)==binding['checkpoint_sha256']
 return {'sequence_id':sequence,'factor_report':factors,'independent_report':result,'native_database_sha256':info['sha256'],'collected_database_sha256':dbinfo['sha256'],'full46_accepted':False,'requires_verified_source_union':True}
