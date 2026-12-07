"""Prepare Linux pair release without publishing, scheduling or executing it."""
from pathlib import Path
import ast,hashlib,json,tarfile,io,datetime
P=Path(__file__).resolve().parent
BASE=P.parent.parent

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ref(f):return dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f))
files=['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','frozen_original_boundary.py','pair-source-pins.json','run_frozen_and_zero_copy_pair.py','execution-plan.json']
package=P/'frozen-pipeline-boundary-candidate.tar'
with package.open('xb') as out:
 with tarfile.open(fileobj=out,mode='w',format=tarfile.USTAR_FORMAT) as t:
  for name in files:
   b=(P/name).read_bytes();m=tarfile.TarInfo(name);m.size=len(b);m.mtime=0;m.mode=0o644;t.addfile(m,io.BytesIO(b))
members={name:dict(bytes=(P/name).stat().st_size,sha256=sha(P/name)) for name in files}
with tarfile.open(package) as t:
 assert {m.name for m in t}==set(files)
with tarfile.open(package) as t:
 for m in t:
  b=t.extractfile(m).read();assert len(b)==members[m.name]['bytes'] and hashlib.sha256(b).hexdigest()==members[m.name]['sha256']
asset=dict(name='frozen-pipeline-boundary-candidate',bytes=package.stat().st_size,sha256=sha(package),members=members)
old=BASE/'boundary-only-clearml-bootstrap.py';assert sha(old)=='4ab0628d3be758731367d63484ad190f8dacccf24019a66a1d1774acae55d865';s=old.read_text();node=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='BOUNDARY_ASSET' for x in n.targets));lines=s.splitlines(keepends=True);start=sum(map(len,lines[:node.value.lineno-1]))+node.value.col_offset;end=sum(map(len,lines[:node.value.end_lineno-1]))+node.value.end_col_offset;s=s[:start]+repr(asset)+s[end:]
needle="command([py,str(candidate/'compare_frozen_pipeline_boundary.py')";assert s.count(needle)==1;s=s.replace(needle,"command([py,str(candidate/'run_frozen_and_zero_copy_pair.py')",1)
needle="  assert result['passed'] and result['batches']==64 and result['samples']==384";assert s.count(needle)==1;s=s.replace(needle,needle+"\n  pair=json.loads((boundary/'original-vs-zero-copy-pair.json').read_bytes())\n  assert pair['passed'] and pair['all_recursive_fingerprints_and_RNG_equal'] and pair['fingerprint_comparisons']==dict(calls=256,complete_batch_calls=192)\n  report.update(original_vs_zero_copy_pair_qualified=True,original_vs_zero_copy_pair_SHA256=sha(boundary/'original-vs-zero-copy-pair.json'))",1)
assert 'torch.distributed.run' not in s;ast.parse(s,feature_version=(3,8));(P/'boundary-only-clearml-bootstrap.py').write_text(s)
# Existing once guards and physical-worker gates remain; this new package/run
# explicitly requires a new concrete grant rather than inheriting old authority.
for name in ['publish_boundary_package_once.py','dispatch_boundary_once.py','collect_boundary_outputs.py']:
 code=(BASE/name).read_text().replace('b063733f650a187e03ac379c1b4760c62db723b0994e4416f25069616e72da55',asset['sha256']).replace('61440',str(asset['bytes'])).replace('4ab0628d3be758731367d63484ad190f8dacccf24019a66a1d1774acae55d865',sha(P/'boundary-only-clearml-bootstrap.py'))
 if name in ['publish_boundary_package_once.py','dispatch_boundary_once.py']:
  needle="    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'";assert code.count(needle)==1;code=code.replace(needle,"    grant=json.loads((HERE/'specific-pair-control-authorization.json').read_bytes())\n    assert grant['human_approved'] is True and grant['package_sha256']=="+repr(asset['sha256'])+" and grant['package_bytes']=="+str(asset['bytes'])+"\n    assert grant['destination']=='http://10.100.34.118:8081' and grant['publication_once'] is True and grant['CPU_pair_once'] is True\n"+needle,1)
 if name=='dispatch_boundary_once.py':
  code=code.replace("'original_eight_rank_once_authorization_consumed': False","'this_CPU_control_consumes_model_retry_authority': False, 'new_model_retry_authorized': False")
 if name=='collect_boundary_outputs.py':
  code=code.replace("ENTRY_SHA = '365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953'","ENTRY_SHA = "+repr(sha(P/'compare_frozen_pipeline_boundary.py')))
  code=code.replace("wanted = {'boundary-output/boundary-result.json', 'boundary-output/boundary-batches.jsonl'}","wanted = {'boundary-output/boundary-result.json', 'boundary-output/boundary-batches.jsonl','boundary-output/original-vs-zero-copy-pair.json'}")
  needle='    result = validate_result(summary, boundary, lines, sha(bp))';assert code.count(needle)==1;code=code.replace(needle,needle+"\n    pair_path=recovered['boundary-output/original-vs-zero-copy-pair.json']\n    pair=json.loads(pair_path.read_bytes())\n    assert pair['passed'] and pair['all_recursive_fingerprints_and_RNG_equal']\n    assert pair['fingerprint_comparisons']==dict(calls=256,complete_batch_calls=192)\n    assert pair['source_pins']==json.loads((HERE/'pair-source-pins.json').read_bytes())\n    assert pair['old_digest_source_independently_retained'] and not pair['model_step_run'] and not pair['original192worker_memory_qualified'] and not pair['OOM_fixed']\n    assert summary['original_vs_zero_copy_pair_qualified'] and summary['original_vs_zero_copy_pair_SHA256']==sha(pair_path)",1)
 ast.parse(code);(P/name).write_text(code)
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),package=str(package),**asset,bootstrap=str(P/'boundary-only-clearml-bootstrap.py'),bootstrap_sha256=sha(P/'boundary-only-clearml-bootstrap.py'),entry=ref(P/'run_frozen_and_zero_copy_pair.py'),original_successful_control_bootstrap=ref(old),source_pins=ref(P/'pair-source-pins.json'),independent_original_digest_source=ref(P/'frozen_original_boundary.py'),full_tar_and_all_member_SHA_readback_passed=True,scope='OriginalLinux64batches384samples;256original/candidate fingerprints including192completebatch comparisons;not model or192worker memory qualification',fresh_three_worker_and_empty_queues_gate_preserved=True,original_resource_runtime_input_gates_preserved=True,no_model_or_optimizer_launch=True,publication_and_CPU_pair_once_authority_required=True,published=False,submitted=False,OOM_fixed=False,full_training_admitted=False)
(P/'boundary-package-preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps({k:v for k,v in proof.items() if k!='members'}))
if __name__=='__main__':pass
