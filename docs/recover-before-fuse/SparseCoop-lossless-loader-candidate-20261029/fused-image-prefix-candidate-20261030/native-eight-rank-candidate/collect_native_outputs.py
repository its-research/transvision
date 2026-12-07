"""Original collector first; fusion-specific source proof required for final acceptance."""
from pathlib import Path
import json,hashlib,sys
from collect_native_outputs_base import main as original_collect
from validate_fused_rank_proof import validate_fused_rows

def main():
    original_collect()
    output=Path(sys.argv[sys.argv.index('--output')+1])
    original=output/'independent-runtime-qualification.json'
    if not original.is_file():return
    base=json.loads(original.read_bytes())
    receipt=json.loads((output/'readback.json').read_bytes())
    summary_file=next(x for x in receipt['artifacts'] if x['name']=='qualification-result')
    data=Path(summary_file['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==summary_file['sha256']
    result=json.loads(data)
    proof=validate_fused_rows(result)
    final=dict(base,fused_prefix_actual16rank_source_binding=proof,
        original_collector_complete_proof_SHA256=hashlib.sha256(original.read_bytes()).hexdigest(),
        OOM_fixed_beyond_this_one_step_not_claimed=True,
        full_training_admitted=False,independent_numeric_acceptance=False)
    with (output/'independent-fused-native-runtime-qualification.json').open('x') as f:
        json.dump(final,f,indent=2);f.write('\n')
    print(json.dumps(dict(fused_original8rank_one_step_qualified=True,full_training_admitted=False)))
if __name__=='__main__':main()
