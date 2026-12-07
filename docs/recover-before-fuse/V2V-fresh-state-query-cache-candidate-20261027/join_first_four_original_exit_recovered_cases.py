"""Join four complete cases only after the unchanged original collector passes with recovered direct exit0 evidence."""
import argparse,datetime,hashlib,importlib.util,json,re
from pathlib import Path
P=Path(__file__).resolve().parent;OUT=P/'unit3-qualified-remaining-once'
EXIT=P/'unit3-original-exit-code-journal-readback-20261027.json';EXIT_SHA='becc04dc4f46d198abdb1d42e74480d4e7704ec13796e09a807aec7fbf698fff'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--observed-collector-exit-code',required=True,type=int);a=ap.parse_args();assert a.observed_collector_exit_code==0 and sha(EXIT)==EXIT_SHA
 evidence=json.loads(EXIT.read_bytes());assert evidence['directly_recorded_exit_code']==0 and not evidence['exit_code_inferred_from_logs_or_process_absence'] and evidence['original_session_id']==89666 and evidence['original_call_id']=='call_f60f489a2eb440b089377a14ce570b9d'
 originals={}
 for row in evidence['original_record_copies_and_byte_offsets']:
  f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256'];originals[row['record_type']]=json.loads(f.read_bytes())['payload']
 assert re.search(r'write_stdin\s*\(\s*\{\s*session_id\s*:\s*89666\b',originals['custom_tool_call']['input'])
 found=[]
 for block in originals['custom_tool_call_output']['output']:
  try:r=json.loads(block.get('text',''))
  except (ValueError,AttributeError):continue
  if isinstance(r,dict) and r.get('chunk_id')=='e2f88e':found.append(r)
 assert len(found)==1 and type(found[0]['exit_code']) is int and found[0]['exit_code']==0 and found[0]==evidence['original_result']
 terminal=OUT/'terminal-readback.json';t=json.loads(terminal.read_bytes());assert t['observed_coordinator_exit_code']==0 and t['all_six_reports_full_SHA_readback'] and t['six_checks_completed'] and t['exact_full81_per_case_assertions_passed']
 for row in t['full_byte_SHA_readback']:
  f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
 old=P/'persistent-report-index-partial-units0-2-corrected-v2.json';assert sha(old)=='200f17c58d4c089eb14bc9eded3ad883c7701e504066b4837ea8034f940e922c';cases=json.loads(old.read_bytes())['cases'];assert len(cases)==3
 new=OUT/'strict-single-case-index.json';extra=json.loads(new.read_bytes())['cases'];assert len(extra)==1;cases=cases+extra;assert len({(r['seed'],r['sequence_id'],r['delay_us']) for r in cases})==4
 helper=P/'verify_partial_report_index.py';assert sha(helper)=='ef039168218afbaaaf6a673d680e5603b88fb84f1f43220830f3af9c43d3efb5';spec=importlib.util.spec_from_file_location('original_exit_recovered_four_case_join',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 index=P/'persistent-report-index-qualified-units0-3-original-exit-v1.json';assert not index.exists();index.write_text(json.dumps({'cases':cases,'scope':'four complete cases; original unit3 exit0 directly recovered from original tool result; full81 not accepted'},indent=2)+'\n');joined=m.verify(index,sha(index));assert joined['counts']['cases']==4 and joined['counts']['events']==603 and joined['counts']['rows']==58235 and not joined['full81_accepted']
 result={'at':datetime.datetime.now().astimezone().isoformat(),'counts':joined['counts'],'cases':joined['cases'],'index':{'path':str(index),'sha256':sha(index)},'original_exit_direct_evidence':{'path':str(EXIT),'sha256':EXIT_SHA},'original_collector_terminal_receipt':{'path':str(terminal),'sha256':sha(terminal)},'observed_original_collector_exit_code':a.observed_collector_exit_code,'exact_complete_full81_per_case_assertions_for_all_four':True,'original_exit_code_inferred':False,'terminal_gate_waived_or_changed':False,'new_numeric_rerun_started':False,'old_three_case_sources_overwritten':False,'original_checker_or_teacher_modified':False,'full81_accepted':False,'full_independent_metrics_complete':False,'full_same_resource_comparisons_complete':False,'full_A_K_complete':False};out=P/'first-four-original-exit-recovered-coverage-readback.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'qualified_partial_counts':joined['counts'],'full81_accepted':False,'receipt':str(out)}))
if __name__=='__main__':main()
