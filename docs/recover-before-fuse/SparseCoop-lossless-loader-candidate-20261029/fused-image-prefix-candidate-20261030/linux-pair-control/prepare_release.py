"""Build a held exact-package release, without API/publication/execution calls."""
from pathlib import Path
import ast,datetime,hashlib,io,json,tarfile
P=Path(__file__).resolve().parent
OLD=P.parent.parent/'zero-copy-batch-digest-candidate-20261030/linux-pair-control'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
files=['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','frozen_original_boundary.py','fused_prefix.py','pair-source-pins.json','run_frozen_and_fused_prefix_pair.py','execution-plan.json']
package=P/'frozen-pipeline-boundary-candidate.tar'
with package.open('xb') as f:
 with tarfile.open(fileobj=f,mode='w',format=tarfile.USTAR_FORMAT) as tar:
  for name in files:
   data=(P/name).read_bytes();m=tarfile.TarInfo(name);m.size=len(data);m.mtime=0;m.mode=0o644;tar.addfile(m,io.BytesIO(data))
members={n:dict(bytes=(P/n).stat().st_size,sha256=sha(P/n)) for n in files}
with tarfile.open(package) as tar:
 assert [m.name for m in tar]==files
with tarfile.open(package) as tar:
 for m in tar:
  b=tar.extractfile(m).read();assert len(b)==members[m.name]['bytes'] and hashlib.sha256(b).hexdigest()==members[m.name]['sha256']
asset=dict(name='frozen-pipeline-boundary-candidate',bytes=package.stat().st_size,sha256=sha(package),members=members)
old_source=(OLD/'boundary-only-clearml-bootstrap.py').read_text();s=old_source
node=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='BOUNDARY_ASSET' for x in n.targets));lines=s.splitlines(keepends=True);start=sum(map(len,lines[:node.value.lineno-1]))+node.value.col_offset;end=sum(map(len,lines[:node.value.end_lineno-1]))+node.value.end_col_offset;s=s[:start]+repr(asset)+s[end:]
s=s.replace('run_frozen_and_zero_copy_pair.py','run_frozen_and_fused_prefix_pair.py').replace('original-vs-zero-copy-pair.json','original-vs-fused-prefix-pair.json').replace('original_vs_zero_copy_pair','original_vs_fused_prefix_pair')
needle="  assert pair['passed'] and pair['all_recursive_fingerprints_and_RNG_equal'] and pair['fingerprint_comparisons']==dict(calls=256,complete_batch_calls=192)";assert s.count(needle)==1
s=s.replace(needle,needle+"\n  assert pair['all_original_vs_fused_pipeline_batches_and_rng_equal'] and pair['coverage']==dict(unique_batches=64,unique_samples=384,pipeline_batches_executed=128,pipeline_samples_processed=768,post_pipeline_rng_comparisons=64,complete_batch_comparisons=64)\n  assert pair['guarded_original_prefix_bindings']==16",1)
assert 'torch.distributed.run' not in s;ast.parse(s,feature_version=(3,8));(P/'boundary-only-clearml-bootstrap.py').write_text(s)
old_pkg=json.loads((OLD/'boundary-package-preparation.json').read_text())
for name in ['publish_boundary_package_once.py','dispatch_boundary_once.py','collect_boundary_outputs.py']:
 code=(OLD/name).read_text().replace(old_pkg['sha256'],asset['sha256']).replace(str(old_pkg['bytes']),str(asset['bytes'])).replace(old_pkg['bootstrap_sha256'],sha(P/'boundary-only-clearml-bootstrap.py'))
 code=code.replace('original-vs-zero-copy-pair.json','original-vs-fused-prefix-pair.json').replace('original_vs_zero_copy_pair','original_vs_fused_prefix_pair')
 if name=='dispatch_boundary_once.py':code=code.replace('SparseCoop original Linux pipeline lossless transport boundary CPU once 20261029','SparseCoop original versus fused image prefix Linux CPU control once 20261030').replace('original Linux CPU full-pipeline boundary64batches384samples; no model or optimizer','original versus fused Linux CPU pipeline64unique batches384samples each; no model or optimizer')
 if name=='collect_boundary_outputs.py':
  old="wanted = {'boundary-output/boundary-result.json', 'boundary-output/boundary-batches.jsonl','boundary-output/original-vs-fused-prefix-pair.json'}"
  new="wanted = {'boundary-output/boundary-result.json', 'boundary-output/boundary-batches.jsonl','boundary-output/original-vs-fused-prefix-pair.json'} | {'boundary-output/'+phase+'/'+name for phase in ['baseline','candidate'] for name in ['boundary-result.json','boundary-batches.jsonl']}"
  assert code.count(old)==1;code=code.replace(old,new)
  needle="    assert summary['original_vs_fused_prefix_pair_qualified'] and summary['original_vs_fused_prefix_pair_SHA256']==sha(pair_path)";assert code.count(needle)==1
  code=code.replace(needle,needle+"\n    from validate_complete_pipeline_pair import validate_pair\n    phases={phase:json.loads(recovered['boundary-output/'+phase+'/boundary-result.json'].read_bytes()) for phase in ['baseline','candidate']}\n    phase_lines={phase:[json.loads(line) for line in recovered['boundary-output/'+phase+'/boundary-batches.jsonl'].read_text().splitlines()] for phase in phases}\n    report_hashes={phase:sha(recovered['boundary-output/'+phase+'/boundary-result.json']) for phase in phases}\n    assert recovered['boundary-output/candidate/boundary-result.json'].read_bytes()==bp.read_bytes()\n    assert phase_lines['candidate']==lines\n    pair_proof=validate_pair(pair,phases,phase_lines,report_hashes)\n    result['original_vs_fused_pipeline_pair']=pair_proof",1)
 ast.parse(code);(P/name).write_text(code)
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),package=str(package.resolve()),**asset,bootstrap=ref(P/'boundary-only-clearml-bootstrap.py'),bootstrap_sha256=sha(P/'boundary-only-clearml-bootstrap.py'),entry=ref(P/'run_frozen_and_fused_prefix_pair.py'),source_pins=ref(P/'pair-source-pins.json'),original_successful_control_bootstrap=ref(OLD/'boundary-only-clearml-bootstrap.py'),full_tar_and_all_member_SHA_readback_passed=True,scope='64unique batches384samples;each baseline/candidate executes64batch384samples,total128/768;fullrecursive fingerprint and post-pipelineRNG paired',original_runtime_resource_physical_intersection_and_empty_queue_gates_preserved=True,CPU_pipeline_only=True,model_or_optimizer_run=False,original192worker_concurrency_qualified=False,OOM_fixed=False,published=False,submitted=False,new_specific_publication_and_CPU_control_authorization_required=True)
(P/'boundary-package-preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(bytes=asset['bytes'],sha256=asset['sha256'],members=len(members))))
