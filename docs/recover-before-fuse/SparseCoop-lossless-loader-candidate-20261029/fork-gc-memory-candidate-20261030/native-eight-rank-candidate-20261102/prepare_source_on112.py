"""Mac transports source/receipts only; derives, checks and packages on112."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent;G=H.parent;S=G.parent;OLD=S/'fused-image-prefix-candidate-20261030/native-eight-rank-candidate'
CPU=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-GC24-report-path-repair-terminal-readback-20261102/complete-GC24worker-control-readback.json')
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,io,tarfile,subprocess,datetime,copy
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-SparseCoop-GC-original8rank-candidate-20261102');root.mkdir(exist_ok=False)
old=root/'old';old.mkdir();inputs=p['old']
for n,b64 in inputs.items():assert Path(n).name==n;(old/n).write_bytes(base64.b64decode(b64,validate=True))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=json.loads((old/'release-preparation.json').read_bytes());assert prior['asset']['sha256']=='17a6828df53dd1d008cf0b6df09921bbdc42adcf9f09bb574538a30c98814c46'
assert sha(old/'frozen-native-transport-candidate.tar')==prior['asset']['sha256']
for n,pin in prior['asset']['members'].items():assert sha(old/n)==pin['sha256'] and (old/n).stat().st_size==pin['bytes']
assert sha(old/'native-eight-rank-bootstrap.py')==prior['bootstrap_sha256']=='3bad569b66ae194a41d9ad3b7cb3959f7c389006324a91c9e4bbbd5d801c9723'
assert sha(old/'collect_native_outputs.py')==prior['collector_sha256']
for n,b64 in p['new'].items():
 assert Path(n).name==n;raw=base64.b64decode(b64,validate=True);(root/n).write_bytes(raw)
for n,pin in [('gc_native_loader.py','a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9'),('fork_gc_lifecycle.py','28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb')]:assert sha(root/n)==pin
assert sha(root/'complete-GC24-control-source-proof.json')=='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
cp=json.loads((root/'complete-GC24-control-source-proof.json').read_bytes());assert cp['task_id']=='49b7ee412456475d9514b7f78ccbada6' and cp['status']=='completed' and cp['complete825file_scope']['actual_Linux24worker_control_qualified'] is True
assert cp['complete825file_scope']['complete_output_files']==825 and cp['complete825file_scope']['unique_compared_batches']==64 and cp['complete825file_scope']['unique_compared_samples']==384
assert cp['qualification']['original192worker_model_qualified'] is False and cp['qualification']['OOM_fixed'] is False
for n in prior['asset']['members']:
 if n not in ('qualify_eight_rank.py','native-integration-contract.json'):(root/n).write_bytes((old/n).read_bytes())
def once(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
entry=(old/'qualify_eight_rank.py').read_text();original=entry
entry=once(entry,'import os,json,time,datetime,traceback,logging,random,resource','import os,json,time,datetime,traceback,logging,random,resource,hashlib')
import_old='from qualified_native_loader import bind_original_native_builder,read_own_memory,bind_fused_dataset'
entry=once(entry,import_old,import_old+'\nfrom gc_native_loader import bind_gc_original_native_builder')
entry=once(entry,'loader=bind_original_native_builder(build_dataloader)(','loader=bind_gc_original_native_builder(build_dataloader)(')
anchor=" r['sampler']=type(loader.batch_sampler).__name__"
extra=""" assert type(loader).__name__=='GCForkNativeLoader' and loader.num_workers==24 and loader.prefetch_factor==2 and loader.batch_sampler.batch_size==6
 gc_source=Path(__file__).resolve().parent
 assert hashlib.sha256((gc_source/'gc_native_loader.py').read_bytes()).hexdigest()=='a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9'
 assert hashlib.sha256((gc_source/'fork_gc_lifecycle.py').read_bytes()).hexdigest()=='28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb'
 assert hashlib.sha256((gc_source/'complete-GC24-control-source-proof.json').read_bytes()).hexdigest()=='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
 r['gc_fork_binding']=dict(kind='qualified_Linux24worker_GC_lifecycle_native_trial_v1',loader_class=type(loader).__name__,gc_source_SHA256='a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9',lifecycle_source_SHA256='28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb',prior_control_task='49b7ee412456475d9514b7f78ccbada6',prior_control_proof_SHA256='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca',original_model_loss_optimizer_changed=False)
"""
entry=once(entry,anchor,extra+anchor)
restore=entry.replace(extra,'').replace(import_old+'\nfrom gc_native_loader import bind_gc_original_native_builder',import_old).replace('loader=bind_gc_original_native_builder(build_dataloader)(','loader=bind_original_native_builder(build_dataloader)(').replace('import os,json,time,datetime,traceback,logging,random,resource,hashlib','import os,json,time,datetime,traceback,logging,random,resource')
assert ast.dump(ast.parse(restore),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False)
(root/'qualify_eight_rank.py').write_text(entry)
contract=json.loads((old/'native-integration-contract.json').read_bytes());contract.update(GC_source_SHA256=sha(root/'gc_native_loader.py'),GC_lifecycle_SHA256=sha(root/'fork_gc_lifecycle.py'),GC24_complete_proof_SHA256=sha(root/'complete-GC24-control-source-proof.json'),GC24_task='49b7ee412456475d9514b7f78ccbada6',prior_failed_fused_native_task='bee9ce794b6a409da94e810ea7c5529c',actual16rank384worker_policy_required=True,new_publication_or_model_retry_authority_received=False)
(root/'native-integration-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
names=list(prior['asset']['members'])+['fork_gc_lifecycle.py','gc_native_loader.py','complete-GC24-control-source-proof.json','validate_gc_rank_proof.py']
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as tar:
 for n in names:
  raw=(root/n).read_bytes();m=tarfile.TarInfo(n);m.size=len(raw);m.mtime=0;m.mode=0o644;tar.addfile(m,io.BytesIO(raw))
(root/'frozen-native-transport-candidate.tar').write_bytes(buf.getvalue())
asset=dict(name='frozen-native-transport-candidate',bytes=len(buf.getvalue()),sha256=sha(root/'frozen-native-transport-candidate.tar'),members={n:dict(bytes=(root/n).stat().st_size,sha256=sha(root/n)) for n in names})
with tarfile.open(root/'frozen-native-transport-candidate.tar') as tar:
 assert tar.getnames()==names
 for m in tar:assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==asset['members'][m.name]['sha256']
bootstrap=(old/'native-eight-rank-bootstrap.py').read_text();tree=ast.parse(bootstrap);node=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='NATIVE_ASSET' for y in x.targets));lines=bootstrap.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['NATIVE_ASSET = '+repr(asset)+'\n'];bootstrap=''.join(lines)
extra_boot="  from validate_gc_rank_proof import validate_gc_tree\n  report['GC_fork_16rank_source_and_policy']=validate_gc_tree(out)\n"
bootstrap=once(bootstrap,"  report['eight_card_runtime_qualified']=True",extra_boot+"  report['eight_card_runtime_qualified']=True")
rest=bootstrap.replace(extra_boot,'');tree=ast.parse(rest);node=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='NATIVE_ASSET' for y in x.targets));lines=rest.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['NATIVE_ASSET = '+repr(prior['asset'])+'\n'];rest=''.join(lines)
assert ast.dump(ast.parse(rest),include_attributes=False)==ast.dump(ast.parse((old/'native-eight-rank-bootstrap.py').read_text()),include_attributes=False)
(root/'native-eight-rank-bootstrap.py').write_text(bootstrap)
for n in ('collect_native_outputs_base.py','validate_fused_rank_proof.py'):(root/n).write_bytes((old/n).read_bytes())
(root/'collect_fused_native_outputs.py').write_bytes((old/'collect_native_outputs.py').read_bytes())
(root/'collect_native_outputs.py').write_text(p['collector'])
for path in root.glob('*.py'):
 compile(path.read_bytes(),str(path),'exec');ast.parse(path.read_text(),feature_version=(3,8))
r=subprocess.run([sys.executable,'-B',str(root/'check_gc_native_evidence.py')],capture_output=True,text=True);(root/'controls.stdout.log').write_text(r.stdout);(root/'controls.stderr.log').write_text(r.stderr);assert r.returncode==0,r.stderr
controls=json.loads(r.stdout);assert controls['actual192worker_model_qualified'] is False
prep=dict(at=datetime.datetime.now().astimezone().isoformat(),asset=asset,package_path=str(root/'frozen-native-transport-candidate.tar'),complete_package_and_member_readback_passed=True,bootstrap_sha256=sha(root/'native-eight-rank-bootstrap.py'),collector_sha256=sha(root/'collect_native_outputs.py'),original_fused_collector_sha256=sha(root/'collect_fused_native_outputs.py'),original_collector_sha256=sha(root/'collect_native_outputs_base.py'),prior_preparation_sha256=sha(old/'release-preparation.json'),GC24_complete_readback_SHA256=sha(root/'complete-GC24-control-source-proof.json'),scope='both original sides one8rank optimizerstep each;batch6/rank,workers24/rank,prefetch2; only CPU-qualified GC fork lifecycle added',original_qualifier_AST_reverse_equal=True,original_bootstrap_AST_reverse_equal_except_asset_and_extra_GC_proof=True,all_original_collector_gates_retained=True,software_controls=controls,new_specific_publication_and_model_retry_authority_required=True,publication_authorized=False,model_retry_authorized=False,remote_task_submitted=False,OOM_fixed=False,full_training_admitted=False)
(root/'release-preparation.json').write_text(json.dumps(prep,indent=2)+'\n')
files=[dict(name=n,bytes=(root/n).stat().st_size,sha256=sha(root/n),data=base64.b64encode((root/n).read_bytes()).decode()) for n in ['qualify_eight_rank.py','native-integration-contract.json','native-eight-rank-bootstrap.py','collect_native_outputs.py','release-preparation.json','frozen-native-transport-candidate.tar']]
print(json.dumps(dict(preparation=prep,generated_files=files)))
'''
collector='''"""Original fused/runtime/numerical-sanity gates first; additionally bind all GC workers."""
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
 with (output/'independent-GC-native-runtime-qualification.json').open('x') as f:json.dump(result,f,indent=2);f.write('\\n')
 print(json.dumps(dict(original8rank_GC_one_step_runtime_qualified=True,full_training_admitted=False)))
if __name__=='__main__':main()
'''
files={n:(OLD/n).read_bytes() for n in json.loads((OLD/'release-preparation.json').read_bytes())['asset']['members']}
for n in ('release-preparation.json','frozen-native-transport-candidate.tar','native-eight-rank-bootstrap.py','collect_native_outputs.py','collect_native_outputs_base.py','validate_fused_rank_proof.py'):files[n]=(OLD/n).read_bytes()
new={n:(H/n).read_bytes() for n in ('validate_gc_rank_proof.py','check_gc_native_evidence.py')}
for n in ('fork_gc_lifecycle.py','gc_native_loader.py'):new[n]=(G/n).read_bytes()
new['complete-GC24-control-source-proof.json']=CPU.read_bytes()
payload=dict(old={n:base64.b64encode(b).decode() for n,b in files.items()},new={n:base64.b64encode(b).decode() for n,b in new.items()},collector=collector)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True)
with (H/'source-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,real_native_execution=False),f,indent=2)
assert r.returncode==0,r.stderr
out=json.loads(r.stdout)
for row in out['generated_files']:
 with (H/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
with (H/'source-preparation-on112.json').open('x') as f:json.dump({k:v for k,v in out.items() if k!='generated_files'},f,indent=2)
print(json.dumps({'package_bytes':out['preparation']['asset']['bytes'],'members':len(out['preparation']['asset']['members']),'SHA256':out['preparation']['asset']['sha256'],'controls':out['preparation']['software_controls']['control_count'],'publication':False,'model_execution':False}))
