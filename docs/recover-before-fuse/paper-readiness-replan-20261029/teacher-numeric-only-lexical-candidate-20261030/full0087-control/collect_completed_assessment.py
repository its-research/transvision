"""Collect the same approved local pair after its independent checker exits.
No numerical execution, automatic retry, Task mutation or publication.
"""
from pathlib import Path
import json,hashlib,datetime,subprocess
HERE=Path(__file__).resolve().parent
OUT=HERE/'once-output'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
def ref(path):return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
def main():
 terminal=HERE/'execution/terminal.json';target=HERE/'complete-source-and-result-assessment.json'
 if not terminal.exists():
  start=json.loads((HERE/'execution/numeric-process-start.json').read_bytes());pid=start['PID']
  r=subprocess.run(['ps','-p',str(pid),'-o','pid=,etime=,time=,stat=,command='],capture_output=True,text=True)
  live=r.returncode==0 and str(HERE/'compare_once.py') in r.stdout
  print(json.dumps(dict(state='verified_wait' if live else 'terminal_not_yet_observed_check_same_wrapper',PID=pid,actual_process=r.stdout,retry_or_restart=False)));return
 t=json.loads(terminal.read_bytes())
 if not t['success']:
  print(json.dumps(dict(state='failed_preserve_no_retry',terminal=t,output_preserved=True)));return
 assert t['numerical_exit_code']==t['readback_exit_code']==0
 report=OUT/'independent-paired-readback.json';assert ref(report)==t['collected_report']
 d=json.loads(report.read_bytes());assert d['source_bound_local_optimization_control_qualified']
 assert d['semantic_ATOL_RTOL']==[1e-8,1e-8] and d['numeric_functions_recomputed_for_every_candidate']
 assert d['two_phases_are_same_20_events_not_40_distinct_events']
 assert d['all_seven_source_members_fully_SHA_verified'] and d['all_control_artifacts_fully_SHA_verified']
 assert d['checker']==ref(HERE/'independent_readback.py')
 assert d['checker']['sha256']=='23d7b3792eb65c503d32f883dbc69dc50e0d463955e00c0aa43c81ed462ae30a'
 for pin in d['evidence']:
  path=Path(pin['path']);assert path.is_relative_to(OUT)
  assert not any(q.is_symlink() for q in [path,*path.parents]) and ref(path)==pin
 assert sha(OUT/'original0087.sqlite')==d['original_database_SHA']=='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
 phases={}
 for phase,r in d['phases'].items():
  assert phase in ('numeric','trajectory') and r['events']==20 and r['labels']==17307
  assert r['all_label_result_digests_byte_equal'] and r['all_frozen_summary_values_equal_except_elapsed']
  structural=r['structural'];assert structural['lexical_cache_enabled'] is (phase=='numeric')
  if phase=='trajectory':
   cache=structural['lexical_cache_stats'];assert cache['hits']==cache['misses']==cache['currsize']==0
  phases[phase]={k:r[k] for k in ['events','labels','baseline_wall_seconds','candidate_wall_seconds','baseline_CPU_seconds','candidate_CPU_seconds','observed_wall_reduction_fraction']}
 assert set(phases)=={'numeric','trajectory'}
 baseline_CPU=sum(r['baseline_CPU_seconds'] for r in phases.values());candidate_CPU=sum(r['candidate_CPU_seconds'] for r in phases.values())
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),state='completed_exact_local_control_independently_read_back',terminal=ref(terminal),independent_report=ref(report),all_listed_small_artifacts_current_SHA_reread=True,original_database_current_SHA_reread=True,phases=phases,total_baseline_wall_seconds=d['two_phase_baseline_wall_seconds'],total_candidate_wall_seconds=d['two_phase_candidate_wall_seconds'],observed_total_wall_reduction_fraction=d['observed_two_phase_wall_reduction_fraction'],total_baseline_CPU_seconds=baseline_CPU,total_candidate_CPU_seconds=candidate_CPU,observed_total_CPU_reduction_fraction=1-candidate_CPU/baseline_CPU,actual_attempt_wall_seconds=t['wall_seconds'],wrapper_child_CPU_seconds=t['child_CPU_seconds'],original442factor_rows_qualification_retained_not_rerun=True,semantic_ATOL_RTOL=[1e-8,1e-8],same_resource_isolated_three_repeat_benchmark=False,Linux_qualification=False,full46_accepted=False,new_scientifically_qualified_sequences=0,remote_tasks_changed=False,recommendation='Preserve current remote jobs. Local exactness is established only for0087; Linux and large-sequence applicability remain unqualified. Shared single-pair timing is diagnostic.',collector=ref(Path(__file__)))
 if target.exists():
  previous=json.loads(target.read_bytes());assert previous['terminal']==result['terminal'] and previous['independent_report']==result['independent_report'];print(json.dumps(previous));return
 with target.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
