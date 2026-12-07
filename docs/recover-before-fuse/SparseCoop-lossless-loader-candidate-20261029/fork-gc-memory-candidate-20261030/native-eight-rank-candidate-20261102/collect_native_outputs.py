"""Original fused/runtime/numerical-sanity gates first; additionally bind all GC workers."""
from pathlib import Path
import hashlib,json,sys
from collect_fused_native_outputs import main as original_fused_collect
from validate_gc_rank_proof import validate_gc_archive

def main():
 original_fused_collect()
 output=Path(sys.argv[sys.argv.index('--output')+1]);fused=output/'independent-fused-native-runtime-qualification.json'
 if not fused.is_file():return
 base=json.loads(fused.read_bytes());receipt=json.loads((output/'readback.json').read_bytes())
 artifact=next(x for x in receipt['artifacts'] if x['name']=='partial-or-complete-rank-reports');archive=Path(artifact['path'])
 h=hashlib.sha256()
 with archive.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 assert h.hexdigest()==artifact['sha256'];proof=validate_gc_archive(archive)
 summary=next(x for x in receipt['artifacts'] if x['name']=='qualification-result');raw=Path(summary['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==summary['sha256'];actual=json.loads(raw)
 assert actual['GC_fork_16rank_source_and_policy']==proof
 result=dict(base,GC_actual16rank384worker_source_policy=proof,original_fused_collector_proof_SHA256=hashlib.sha256(fused.read_bytes()).hexdigest(),OOM_fixed_beyond_this_one_step_not_claimed=True,full_training_admitted=False,independent_numeric_acceptance=False)
 with (output/'independent-GC-native-runtime-qualification.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(dict(original8rank_GC_one_step_runtime_qualified=True,full_training_admitted=False)))
if __name__=='__main__':main()
