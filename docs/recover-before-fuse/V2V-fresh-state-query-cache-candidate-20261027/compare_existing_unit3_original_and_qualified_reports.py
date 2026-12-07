"""Compare existing report result dictionaries only; no numerical execution or full acceptance."""
from pathlib import Path
import argparse,datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse')
D=B/'local-workspace/transvision/docs/recover-before-fuse/V2V-fresh-state-query-cache-candidate-20261027'
ORIGINAL=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027/independent/fresh_state'
QUALIFIED=D/'unit3-qualified-remaining-once/fresh_state/result.json'
BASE_SHA='40e9da48c11fd1bcd5bbab6f8624e4627121306be533e4cc6caa14e6a359c05d'
BIND_SHA='bf5862b5b4edec0a10d42b846d2861cc0a7ca5ea407bb8f0e283e94e5a44de75'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path);args=a.parse_args()
 assert not __import__('sys').flags.optimize
 assert sha(QUALIFIED)==BASE_SHA and sha(ORIGINAL/'binding.json')==BIND_SHA
 q=json.loads(QUALIFIED.read_bytes());binding=json.loads((ORIGINAL/'binding.json').read_bytes())
 assert q['binding']['database_sha256']==binding['database_sha256'] and q['binding']['manifest_sha256']==binding['manifest_sha256']
 report=ORIGINAL/'result.json'
 if not report.exists():
  print(json.dumps({'ready':False,'reason':'original result.json not yet present','numeric_execution':False,'coverage_changed':False}));return
 assert not (ORIGINAL/'failure.json').exists()
 original_sha=sha(report);o=json.loads(report.read_bytes());assert o['binding']==binding
 for x in [o,q]:
  assert x['full_tracker_accepted'] is False and x['result']['atol']==x['result']['rtol']==1e-8
  assert x['result']['database_sha256']==binding['database_sha256']
 result={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'existing_full_result_dictionary_comparison_only','original_report':{'path':str(report),'sha256':original_sha},'qualified_report':{'path':str(QUALIFIED),'sha256':BASE_SHA},'complete_returned_result_dictionary_equal':o['result']==q['result'],'different_result_keys':[k for k in sorted(set(o['result'])|set(q['result'])) if o['result'].get(k)!=q['result'].get(k)],'original_result':o['result'],'qualified_result':q['result'],'original_wall_seconds':o['wall_seconds'],'qualified_wall_seconds':q['wall_seconds'],'original_CPU_seconds':o['CPU_seconds'],'qualified_CPU_seconds':q['CPU_seconds'],'all_intermediate_arrays_compared_bytewise':False,'formal_same_resource_speedup':False,'original_parent_exit_evidence_verified':False,'numeric_execution':False,'full_tracker_accepted':False,'new_coverage_accepted':False}
 assert args.output and args.output.is_absolute() and args.output.is_relative_to(B) and not any(x.is_symlink() for x in [args.output,*args.output.parents])
 assert sha(report)==original_sha and sha(QUALIFIED)==BASE_SHA and sha(ORIGINAL/'binding.json')==BIND_SHA
 with args.output.open('x') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'ready':True,'complete_returned_result_dictionary_equal':result['complete_returned_result_dictionary_equal'],'new_coverage_accepted':False}))
if __name__=='__main__':main()
