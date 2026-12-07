"""Join only after new complete two-check terminal readback; never infer missing old exits."""
import datetime,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent;Q=P.parent/'V2V-fresh-state-query-cache-candidate-20261027';OUT=P/'unit3-direct-observed-checks-once'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 terminal=OUT/'terminal-readback.json';t=json.loads(terminal.read_bytes());assert t['observed_new_coordinator_exit_code']==0 and t['both_new_child_wait_exit_codes']==0 and t['both_new_checks_independently_recomputed'] and t['exact_complete_full81_per_case_join_passed'] and t['all_six_reports_full_SHA_readback']
 assert not t['old_two_reports_used_as_acceptance_evidence'] and not t['old_parent_exit_code_known_or_inferred'] and not t['original_checker_and_teacher_modified']
 for row in t['full_SHA_readback']:
  f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
 old=Q/'persistent-report-index-partial-units0-2-corrected-v2.json';assert sha(old)=='200f17c58d4c089eb14bc9eded3ad883c7701e504066b4837ea8034f940e922c';a=json.loads(old.read_bytes())['cases'];assert len(a)==3
 new=OUT/'strict-single-case-index.json';b=json.loads(new.read_bytes())['cases'];assert len(b)==1
 cases=a+b;assert len({(r['seed'],r['sequence_id'],r['delay_us']) for r in cases})==4
 helper=P/'verify_partial_report_index.py';assert sha(helper)=='c1f9d24ae1d4a5999c4a3f82be303c31bc0a395c56a84692f792a08c8d421c35';spec=importlib.util.spec_from_file_location('strict_first_four_direct_join',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 index=P/'persistent-report-index-qualified-units0-3-direct-v1.json';assert not index.exists();index.write_text(json.dumps({'cases':cases,'scope':'four complete cases only, new unit3 checks directly recomputed with actual exits; not full81 acceptance'},indent=2)+'\n');r=m.verify(index,sha(index));assert r['counts']['cases']==4 and r['counts']['events']==603 and r['counts']['rows']==58235 and not r['full81_accepted']
 result={'at':datetime.datetime.now().astimezone().isoformat(),'index':{'path':str(index),'sha256':sha(index)},'new_case_terminal_receipt':{'path':str(terminal),'sha256':sha(terminal)},'full81_per_case_assertions_passed_for_all_four_cases':True,'counts':r['counts'],'cases':r['cases'],'old_parent_exit_code_inferred':False,'old_terminal_gate_modified':False,'old_two_reports_reused_for_acceptance':False,'old_four_case_or_three_case_sources_overwritten':False,'full81_accepted':False,'full_K_or_paper_acceptance':False,'full_A_K_complete':False}
 out=P/'first-four-directly-observed-cases-coverage-readback.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'qualified_partial_counts':r['counts'],'full81_accepted':False,'receipt':str(out)}))
if __name__=='__main__':main()
