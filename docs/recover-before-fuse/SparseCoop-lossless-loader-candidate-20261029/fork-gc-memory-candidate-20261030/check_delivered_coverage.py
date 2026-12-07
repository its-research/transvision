"""Pure coverage/hash rejection tests; no input data/model/pipeline imports."""
from pathlib import Path
import ast,copy,datetime,hashlib,json
P=Path(__file__).resolve().parent;path=P/'run_gc_fork_pipeline_control.py'
t=ast.parse(path.read_text());function=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='compare_delivered_rows')
ns=dict(SIDES=['vehicle-side','infrastructure-side']);exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),ns);validate=ns['compare_delivered_rows']
rows={p:[dict(side=s,rank=r,batch=b,delivered_batches=b+1,raw_image_bytes=37601280,wire_image_bytes=123456,parent_decode_rng_unchanged=True,worker_transport_rng_unchanged=True,complete_batch_sha256=hashlib.sha256((s+str(r)+str(b)).encode()).hexdigest(),worker_rng_sha256=hashlib.sha256(('RNG'+s+str(r)+str(b)).encode()).hexdigest()) for s in ns['SIDES'] for r in range(8) for b in range(4)] for p in ['baseline','candidate']}
result=validate(rows);assert result['unique_compared_batches']==64 and result['delivered_samples_both_phases']==768
checks=['exact64unique_eachphase128delivered_768samplecoverage']
mutations=[('missing_batch',lambda x:x['candidate'].pop()),('duplicate_batch',lambda x:x['candidate'].__setitem__(1,x['candidate'][0])),('wrong_complete_bytes',lambda x:x['candidate'][0].update(complete_batch_sha256='0'*64)),('wrong_worker_RNG',lambda x:x['candidate'][0].update(worker_rng_sha256='0'*64)),('wrong_shape_bytes',lambda x:x['candidate'][0].update(raw_image_bytes=1)),('wire_changed',lambda x:x['candidate'][0].update(wire_image_bytes=2)),('raw_invalid_hash',lambda x:x['candidate'][0].update(complete_batch_sha256='invalid')),('worker_rng_changed_by_transport',lambda x:x['candidate'][0].update(worker_transport_rng_unchanged=False)),('parent_rng_changed_by_decode',lambda x:x['candidate'][0].update(parent_decode_rng_unchanged=False)),('wrong_rank',lambda x:x['candidate'][0].update(rank=8)),('wrong_delivered_count',lambda x:x['candidate'][0].update(delivered_batches=7))]
for name,mutate in mutations:
 bad=copy.deepcopy(rows);mutate(bad)
 try:validate(bad)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError('invalid delivered scope admitted: '+name)
assert 'maximum_scheduled_sample_fetches_total=9984' in path.read_text()
checks.append('prefetched_work_explicitly_separate_from768delivered_samples')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,entry_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),synthetic_metadata_only=True,actual_frozen_input_or_worker_model_execution=False,actual_Linux_fidelity_qualified=False)
(P/'gc-worker-delivered-coverage-rejection-controls.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=len(checks),actual_pipeline=False)))
