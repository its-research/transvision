"""Prepare only. Never publish, dispatch or execute a model."""
from pathlib import Path
import ast,datetime,hashlib,io,json,tarfile
P=Path(__file__).resolve().parent
OLD=P.parents[1]/'zero-copy-batch-digest-candidate-20261030/native-memory-attribution-candidate'
F=P.parent
PROOF=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-fused-prefix-Linux-pair-collection-20261030T1855/complete-Linux-boundary-readback.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
 data=data.encode() if isinstance(data,str) else data;p=P/name
 if p.exists():assert p.read_bytes()==data,'preserve candidate: '+name
 else:p.write_bytes(data)
def once(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
proof=json.loads(PROOF.read_bytes())
assert proof['task_id']=='7132a4e2b01c4eb69871ce4d6c983aa8' and proof['task_status']=='completed'
assert proof['complete_registered_bytes_SHA_readback']
assert proof['original_vs_fused_pipeline_pair']['all64_complete_bytes_layout_and_post_pipeline_rng_equal']
for a in proof['source_artifacts']:assert sha(a['path'])==a['sha256'] and Path(a['path']).stat().st_size==a['bytes']
prior=json.loads((OLD/'release-preparation.json').read_bytes())
assert prior['asset']['sha256']=='79ddc2c71627f0de1e734fc382806bc541e13db9f07817d4d10e980a974fa291'
for name,pin in prior['asset']['members'].items():assert sha(OLD/name)==pin['sha256'] and (OLD/name).stat().st_size==pin['bytes']
assert sha(OLD/'native-eight-rank-bootstrap.py')==prior['bootstrap_sha256']
assert sha(OLD/'collect_native_outputs.py')==prior['collector_sha256']
for name in ['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','validate_native_transport.py','readonly_memory_attribution.py','execution-plan.json']:
 save(name,(OLD/name).read_bytes())
assert (F/'fused_prefix.py').read_bytes()==(F/'linux-pair-control/fused_prefix.py').read_bytes()
save('fused_prefix.py',(F/'fused_prefix.py').read_bytes());fusedSHA=sha(P/'fused_prefix.py')
loader=(OLD/'qualified_native_loader.py').read_text()
loader+='''\n\ndef bind_fused_dataset(dataset):
    """Bind the already byte-qualified prefix before any original worker forks."""
    from fused_prefix import SourceBoundFusedImagePrefix, SOURCE_SHA
    source = Path(__file__).resolve().parent / 'fused_prefix.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != FUSED_PREFIX_SHA:
        raise ValueError('qualified fused prefix source identity changed')
    transforms = dataset.pipeline.transforms
    if type(transforms) is not list or len(transforms) < 2:
        raise ValueError('original Compose prefix required')
    before = rng_digest()
    fused = SourceBoundFusedImagePrefix(*transforms[:2])
    replacement = [fused] + transforms[2:]
    if any(a is not b for a,b in zip(replacement[1:],transforms[2:])):
        raise ValueError('downstream transform identity changed')
    if before != rng_digest():
        raise ValueError('prefix binding changed RNG')
    dataset.pipeline.transforms = replacement
    return dataset, dict(kind='frozen_Linux_qualified_fused_image_prefix_v1',
        source_sha256=FUSED_PREFIX_SHA, original_source_SHA=dict(SOURCE_SHA),
        prior_Linux_pair_task='7132a4e2b01c4eb69871ce4d6c983aa8',
        prior_complete_Linux_pair_proof_sha256=FUSED_PAIR_PROOF_SHA,
        original_prefix_names=[type(x).__name__ for x in transforms[:2]],
        original_transform_count=len(transforms),
        downstream_transform_count=len(transforms)-2,
        downstream_transform_objects_preserved=True,
        binding_RNG_unchanged=True, model_or_optimizer_modified=False)
'''
loader+='\nFUSED_PREFIX_SHA = '+repr(fusedSHA)+'\nFUSED_PAIR_PROOF_SHA = '+repr(sha(PROOF))+'\n'
save('qualified_native_loader.py',loader)
entry=(OLD/'qualify_eight_rank.py').read_text()
entry=once(entry,'from qualified_native_loader import bind_original_native_builder,read_own_memory','from qualified_native_loader import bind_original_native_builder,read_own_memory,bind_fused_dataset')
entry=once(entry,' dataset=build_dataset(cfg.data.train)',' dataset,fused_prefix_proof=bind_fused_dataset(build_dataset(cfg.data.train))\n r[\'fused_prefix_binding\']=fused_prefix_proof')
save('qualify_eight_rank.py',entry)
contract=json.loads((OLD/'native-integration-contract.json').read_bytes())
contract.update(prior_failed_native_task='52442f7a2d8a45ffa88d10acaedd56a0',fused_prefix_SHA256=fusedSHA,complete_frozen_Linux_pair_proof_SHA256=sha(PROOF),fused_prefix_actual_per_rank_binding_required=True,model_retry_authority_used=False,new_model_retry_authorized=False)
save('native-integration-contract.json',json.dumps(contract,indent=2)+'\n')
filenames=['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','qualified_native_loader.py','qualify_eight_rank.py','validate_native_transport.py','native-integration-contract.json','execution-plan.json','readonly_memory_attribution.py','fused_prefix.py']
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as tar:
 for name in filenames:
  raw=(P/name).read_bytes();member=tarfile.TarInfo(name);member.size=len(raw);member.mode=0o644;member.mtime=0;tar.addfile(member,io.BytesIO(raw))
save('frozen-native-transport-candidate.tar',buf.getvalue())
asset=dict(name='frozen-native-transport-candidate',bytes=len(buf.getvalue()),sha256=sha(P/'frozen-native-transport-candidate.tar'),members={n:dict(bytes=(P/n).stat().st_size,sha256=sha(P/n)) for n in filenames})
with tarfile.open(P/'frozen-native-transport-candidate.tar') as tar:
 assert set(tar.getnames())==set(filenames)
 for m in tar:assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==asset['members'][m.name]['sha256']
bootstrap=(OLD/'native-eight-rank-bootstrap.py').read_text();tree=ast.parse(bootstrap)
node=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='NATIVE_ASSET' for y in x.targets))
lines=bootstrap.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['NATIVE_ASSET = '+repr(asset)+'\n'];save('native-eight-rank-bootstrap.py',''.join(lines))
save('collect_native_outputs_base.py',(OLD/'collect_native_outputs.py').read_bytes())
# Preserve every original collector gate, then additionally require the fusion proof.
collector='''"""Original collector first; fusion-specific source proof required for final acceptance."""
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
        json.dump(final,f,indent=2);f.write('\\n')
    print(json.dumps(dict(fused_original8rank_one_step_qualified=True,full_training_admitted=False)))
if __name__=='__main__':main()
'''
save('collect_native_outputs.py',collector)
validator='''"""Additional strict per-rank prefix evidence; no replacement for original numeric gates."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parent

def validate_fused_rows(result):
    source=json.loads((P/'release-preparation.json').read_bytes())
    expected=source['asset']['members']['fused_prefix.py']['sha256']
    assert hashlib.sha256((P/'fused_prefix.py').read_bytes()).hexdigest()==expected
    contract=json.loads((P/'native-integration-contract.json').read_bytes())
    assert expected==contract['fused_prefix_SHA256']
    rows=[]
    for side in ['vehicle-side','infrastructure-side']:
        assert len(result[side])==8
        seen=set()
        for row in result[side]:
            rank=row['rank'];assert type(rank) is int and rank in range(8) and rank not in seen
            assert row['side']==side and row['passed'] and row['world_size']==8
            seen.add(rank);proof=row['fused_prefix_binding']
            assert proof['kind']=='frozen_Linux_qualified_fused_image_prefix_v1'
            assert proof['source_sha256']==expected
            assert proof['original_source_SHA']=={'loading.py':'4881cda9912b866865649b60dade35f233f7f2a339d8718eed8e597109dd93f9','augment.py':'ba7d980380e459fe9074d9edc5ba721e5fb6a14d7f61c9237bd335ca780b1a2e'}
            assert proof['prior_Linux_pair_task']=='7132a4e2b01c4eb69871ce4d6c983aa8'
            assert proof['prior_complete_Linux_pair_proof_sha256']==contract['complete_frozen_Linux_pair_proof_SHA256']
            assert proof['original_prefix_names']==['LoadMultiViewImageFromFiles','ResizeCropFlipImage']
            assert type(proof['original_transform_count']) is int and proof['original_transform_count']>=2
            assert proof['downstream_transform_count']==proof['original_transform_count']-2
            assert proof['downstream_transform_objects_preserved'] is True
            assert proof['binding_RNG_unchanged'] is True and proof['model_or_optimizer_modified'] is False
            rows.append(dict(side=side,rank=rank,prefix_sha256=expected))
        assert seen==set(range(8))
    return dict(actual_rank_bindings=rows,original_collector_also_required=True,full_training_admitted=False)
'''
save('validate_fused_rank_proof.py',validator)
prep=dict(at=datetime.datetime.now().astimezone().isoformat(),asset=asset,package_path=str(P/'frozen-native-transport-candidate.tar'),complete_package_and_member_readback_passed=True,bootstrap_sha256=sha(P/'native-eight-rank-bootstrap.py'),collector_sha256=sha(P/'collect_native_outputs.py'),original_collector_sha256=sha(P/'collect_native_outputs_base.py'),prior_preparation_sha256=sha(OLD/'release-preparation.json'),qualified_Linux_control=dict(path=str(PROOF),sha256=sha(PROOF)),scope='both original sides one8rank optimizerstep each;batch6/rank,workers24/rank,prefetch2;only qualified fused image prefix added;original sampler/loss/optimizer/source budgets unchanged',new_specific_publication_and_model_retry_authority_required=True,publication_authorized=False,model_retry_authorized=False,remote_task_submitted=False,OOM_fixed=False,full_training_admitted=False)
save('release-preparation.json',json.dumps(prep,indent=2)+'\n')
for path in P.glob('*.py'):ast.parse(path.read_text(),feature_version=(3,8))
# Adapt same strict publication/idle-worker/queue/one-attempt guards, never create a grant.
pub=(OLD/'publish_native_package_once.py').read_text().replace(prior['asset']['sha256'],asset['sha256']).replace('BYTES = '+str(prior['asset']['bytes']),'BYTES = '+str(asset['bytes'])).replace('zero-copy native memory attribution candidate publication once 20261030','fused prefix original8rank candidate publication once 20261030')
save('publish_native_package_once.py',pub)
d=(OLD/'dispatch_native_once.py').read_text().replace(prior['asset']['sha256'],asset['sha256']).replace(prior['bootstrap_sha256'],prep['bootstrap_sha256']).replace('==81920','=='+str(asset['bytes'])).replace('== 81920','== '+str(asset['bytes']))
d=d.replace('zero-copy original8rank memory-attribution runtime qualification once 20261030','fused prefix original8rank runtime qualification once 20261030')
needle="        parent = Task.get_task(task_id=PARENT); parent.reload()"
extra="        previous=Task.get_task(task_id='52442f7a2d8a45ffa88d10acaedd56a0');previous.reload()\n        assert str(previous.status)=='failed', 'preserve preceding memory-attribution failure'\n        cpu_control=Task.get_task(task_id='7132a4e2b01c4eb69871ce4d6c983aa8');cpu_control.reload()\n        assert str(cpu_control.status)=='completed'\n        assert cpu_control.artifacts['qualification-result'].hash=='3ccc43a6ccb43224bf91da32d3a2aac55bbeb6a869b5f538a8ea663d993e4217'\n"
d=once(d,needle,extra+needle);save('dispatch_native_once.py',d)
print(json.dumps(dict(package_bytes=asset['bytes'],members=len(asset['members']),sha256=asset['sha256'],publication=False,model_execution=False)))
