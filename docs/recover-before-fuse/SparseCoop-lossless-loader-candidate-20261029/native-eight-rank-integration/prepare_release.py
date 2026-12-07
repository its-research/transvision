"""Prepare immutable native one-step candidate and collector; never publish/dispatch."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,io,json,tarfile
P=Path(__file__).resolve().parent
OLD=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_same(p,data):
 if p.exists():
  if p.read_bytes()!=data:raise ValueError('preserve immutable prepared file '+str(p))
 else:p.write_bytes(data)
assert json.loads((P/'local-native-integration-controls.json').read_text())['all_passed']
assert json.loads((P/'collector-software-controls.json').read_text())['all_passed']
contract={'scope':'both original sides, one model optimizer step each with8original ranks; not full training','original_entry_sha256':sha(OLD/'qualify_eight_rank.py'),'source_builder_sha256':'34bc29c469370eb88c8ae4ae9fb6f857a26bc014de92664bb6def26005ddaecc','global_batch':48,'per_rank_batch':6,'world_size':8,'workers_per_rank':24,'prefetch':2,'original_training_budget_retained':True,'FP16_loss_scale':32,'complete_transport_trace_required':True,'native_Linux_memory_qualification_pending':True,'training_or_OOM_success_predeclared':False,'model_numeric_reference_parity_claimed':False,'original_input_manifest_sha256':'bec9c6a6a999ffdfc1ddfdd0abb3aa4ca9ad1a07f634fcb95ed1a2d30c9ebaec','original_execution_plan_sha256':sha(OLD/'execution-plan.json')}
write_same(P/'native-integration-contract.json',(json.dumps(contract,indent=2)+'\n').encode())
files={n:P/n for n in ['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','qualified_native_loader.py','qualify_eight_rank.py','validate_native_transport.py','native-integration-contract.json']}
files['execution-plan.json']=OLD/'execution-plan.json'
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as ar:
 for name,path in files.items():
  raw=path.read_bytes();m=tarfile.TarInfo(name);m.size=len(raw);m.mode=0o644;m.mtime=0;ar.addfile(m,io.BytesIO(raw))
pkg=P/'frozen-native-transport-candidate.tar';write_same(pkg,buf.getvalue())
asset={'name':'frozen-native-transport-candidate','bytes':pkg.stat().st_size,'sha256':sha(pkg),'members':{n:{'bytes':f.stat().st_size,'sha256':sha(f)} for n,f in files.items()}}
with tarfile.open(pkg) as ar:
 seen=set()
 for m in ar:
  assert m.isfile() and m.name in asset['members'] and m.name not in seen
  raw=ar.extractfile(m).read();r=asset['members'][m.name];assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256'];seen.add(m.name)
 assert seen==set(files)
spec=importlib.util.spec_from_file_location('boundary_preparation',P.parent/'prepare_boundary_bootstrap.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
fetch=mod.FETCH.replace('BOUNDARY','NATIVE').replace('boundary','native').replace('ASSET_LITERAL',repr(asset)).replace('CPU native run','native one-step run')
src=(OLD/'memory-diagnostic-candidate/diagnostic-bootstrap.py').read_text()
assert hashlib.sha256(src.encode()).hexdigest()=='9adc51cff8ea92a2696cd41c539dd6680e1caad3d0b36e91590d27de68fbcd81'
src=src.replace('def main():',fetch+'\ndef main():',1)
needle="  assert not Path('/opt/cooptrack').exists() and not Path('/work/native-py38-venv').exists()"
assert src.count(needle)==1
src=src.replace(needle,"  candidate=load_native_candidate(t,out)\n  report['native_transport_package']=NATIVE_ASSET\n"+needle,1)
src=src.replace("PYTHONPATH=str(w/'author-source')", "PYTHONPATH=str(candidate)+':'+str(w/'author-source')")
assert src.count("str(out/'qualify_eight_rank.py')")==1
src=src.replace("str(out/'qualify_eight_rank.py')", "str(candidate/'qualify_eight_rank.py')")
needle="  report['eight_card_runtime_qualified']=True"
replacement="  sys.path.insert(0,str(candidate))\n  from validate_native_transport import validate_tree\n  report['transport_trace_coverage']=validate_tree(out)\n"+needle
assert src.count(needle)==1;src=src.replace(needle,replacement)
if 'import sys' not in src.split('def diagnostic_memory_sample')[0]:
 src='import sys\n'+src
ast.parse(src);bootstrap=P/'native-eight-rank-bootstrap.py';write_same(bootstrap,src.encode())
collector=(OLD/'memory-diagnostic-candidate/collect_diagnostic_outputs.py').read_text()
collector=collector.replace('N=Path(__file__).resolve().parent',"N=Path(__file__).resolve().parent\nORIGINAL_RUNTIME=Path("+repr(str(OLD.parent))+ ")\nfrom validate_native_transport import validate_archive")
start=collector.index(" sub=N/'submission.json'");end=collector.index(' rows=[]',start) if ' rows=[]' in collector[start:] else -1
# Replace only the known original preamble, retaining frozen report numeric checks.
old=" sub=N/'submission.json'\n if not sub.exists():print(json.dumps(dict(native_task_submitted=False,publication_dependency_pending=True)));return\n s=json.loads(sub.read_text());assert s.get('task_id');t=Task.get_task(task_id=s['task_id']);assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==s['source_sha256']"
new=" import argparse\n ap=argparse.ArgumentParser();ap.add_argument('--task-id',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()\n prep=json.loads((N/'release-preparation.json').read_text());t=Task.get_task(task_id=a.task_id);t.reload();assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==prep['bootstrap_sha256']"
assert old in collector;collector=collector.replace(old,new)
old=" out=N/('collected-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'));out.mkdir();rows=[]"
new=" out=a.output.resolve();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse').resolve());out.mkdir(exist_ok=False);rows=[]"
assert old in collector;collector=collector.replace(old,new)
collector=collector.replace("contract_path=N.parent.parent/'original-full-training-stage-contract-20261024.json'","contract_path=ORIGINAL_RUNTIME/'original-full-training-stage-contract-20261024.json'")
collector=collector.replace("N.parent.parent/'author-source'/c['config']","ORIGINAL_RUNTIME/'author-source'/c['config']")
old=" assert result['eight_card_runtime_qualified'] and result['SM75_native_runtime_loaded'];assert result['full_training_admitted'] is False and result['independent_numeric_acceptance'] is False"
new=old+"\n assert result['native_transport_package']==prep['asset']\n assert summary['container_cgroup_oom_kill_increment']==0,'actual cgroupOOM observed or unavailable; do not qualify'\n transport=validate_archive(reports['partial-or-complete-rank-reports']['path'])\n assert transport==result['transport_trace_coverage']"
assert old in collector;collector=collector.replace(old,new)
needle="accepted=dict(task_id=t.id,original_eight_rank_runtime_qualified=True"
assert needle in collector;collector=collector.replace(needle,"accepted=dict(transport_trace_coverage=transport,model_numeric_reference_parity_claimed=False,lossless_transport_candidate=True,task_id=t.id,original_eight_rank_runtime_qualified=True")
write_same(P/'collect_native_outputs.py',collector.encode());ast.parse(collector)
for p in (P/'qualified_native_loader.py',P/'qualify_eight_rank.py',P/'validate_native_transport.py'):ast.parse(p.read_text(),feature_version=(3,8))
preparation={'at':datetime.datetime.now().astimezone().isoformat(),'asset':asset,'package_path':str(pkg),'complete_package_and_member_readback_passed':True,'bootstrap_sha256':sha(bootstrap),'collector_sha256':sha(P/'collect_native_outputs.py'),'original_bootstrap_sha256':'9adc51cff8ea92a2696cd41c539dd6680e1caad3d0b36e91590d27de68fbcd81','original_numeric_rank_checks_preserved':True,'local_integration_controls':12,'collector_parser_controls':15,'scope':'8ranks batch6 workers24 prefetch2 original one-step per side with lossless image pipe; does not admit training','admission_scope':'original50GiB MemAvailable,100GiB disk,8originalSM75UUID and idlephysicalhost are attempt admission only; actual192-worker/modelmemory andOOMabsence must be measured in this one-shot qualification','original_eight_rank_retry_authority_unconsumed':True,'specific_new_package_publication_authority_required':True,'dispatch_helper_ready':False,'release_ready':False,'remote_task_submitted':False,'source_bytes_or_models_modified':False}
with (P/'release-preparation.json').open('x') as f:json.dump(preparation,f,indent=2);f.write('\n')
print(json.dumps({'asset':{k:v for k,v in asset.items() if k!='members'},'members':len(asset['members']),'bootstrap_and_collector_prepared':True,'not_published':True}))
