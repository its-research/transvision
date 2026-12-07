"""Prepare a held candidate. No publication, dispatch or model execution."""
from pathlib import Path
import ast,datetime,hashlib,io,json,tarfile
P=Path(__file__).resolve().parent
N=P.parents[1]/'native-eight-rank-integration'
Z=P.parent
assert N.is_dir()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,raw):
 if isinstance(raw,str):raw=raw.encode()
 if p.exists():assert p.read_bytes()==raw,'preserve previous candidate bytes'
 else:p.write_bytes(raw)
def replace_once(s,old,new):
 assert s.count(old)==1,(old,s.count(old))
 return s.replace(old,new,1)
proof=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-zero-copy-Linux-pair-collection-20261030T1705/complete-Linux-boundary-readback.json')
qualified=json.loads(proof.read_bytes())
assert qualified['full_pipeline_boundary_byte_and_RNG_checks_passed'] and qualified['complete_registered_bytes_SHA_readback']
assert sha(Z/'compare_frozen_pipeline_boundary.py')=='dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d'
for name in ['lossless_image_loader.py','validate_native_transport.py','execution-plan.json']:
 if name=='execution-plan.json':
  source=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card')/name
 else:source=N/name
 save(P/name,source.read_bytes())
save(P/'compare_frozen_pipeline_boundary.py',(Z/'compare_frozen_pipeline_boundary.py').read_bytes())
loader=(N/'qualified_native_loader.py').read_text()
loader=replace_once(loader,"BOUNDARY_SHA = '365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953'","BOUNDARY_SHA = 'dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d'")
loader=replace_once(loader,'    return row\n','    from readonly_memory_attribution import self_snapshot\n    row[\'PSS_USS_own_process\'] = self_snapshot()\n    stat = Path(\'/sys/fs/cgroup/memory.stat\')\n    try: row[\'memory.stat\'] = stat.read_text()\n    except OSError as exc: row[\'memory.stat\'] = {\'unavailable\': str(exc)}\n    return row\n')
save(P/'qualified_native_loader.py',loader)
entry=(N/'qualify_eight_rank.py').read_text()
entry=replace_once(entry,'from qualified_native_loader import bind_original_native_builder','from qualified_native_loader import bind_original_native_builder,read_own_memory')
entry=replace_once(entry,"stage=stage,wall=time.monotonic()-started)","stage=stage,wall=time.monotonic()-started,memory=read_own_memory())")
save(P/'qualify_eight_rank.py',entry)
contract=json.loads((N/'native-integration-contract.json').read_text())
contract.update(zero_copy_digest_original_Linux_control_SHA256=sha(proof),readonly_PSS_USS_and_cgroup_stat=True,model_retry_authority_used=False,diagnostic_sampling_changes_numerical_contract=False)
save(P/'native-integration-contract.json',json.dumps(contract,indent=2)+'\n')
files={n:P/n for n in ['lossless_image_loader.py','compare_frozen_pipeline_boundary.py','qualified_native_loader.py','qualify_eight_rank.py','validate_native_transport.py','native-integration-contract.json','execution-plan.json','readonly_memory_attribution.py']}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as t:
 for n,p in files.items():
  raw=p.read_bytes();m=tarfile.TarInfo(n);m.size=len(raw);m.mode=0o644;m.mtime=0;t.addfile(m,io.BytesIO(raw))
pkg=P/'frozen-native-transport-candidate.tar';save(pkg,buf.getvalue())
asset=dict(name='frozen-native-transport-candidate',bytes=pkg.stat().st_size,sha256=sha(pkg),members={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in files.items()})
with tarfile.open(pkg) as t:
 assert set(t.getnames())==set(files)
 for m in t:
  raw=t.extractfile(m).read();assert len(raw)==asset['members'][m.name]['bytes'] and hashlib.sha256(raw).hexdigest()==asset['members'][m.name]['sha256']
bootstrap=(N/'native-eight-rank-bootstrap.py').read_text();tree=ast.parse(bootstrap)
node=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='NATIVE_ASSET' for t in x.targets))
lines=bootstrap.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['NATIVE_ASSET = '+repr(asset)+'\n'];bootstrap=''.join(lines)
bootstrap=replace_once(bootstrap,'def diagnostic_memory_sample():\n import os,time','MEMORY_ATTRIBUTION = None\nDIAGNOSTIC_ROTATION = 0\n\ndef diagnostic_memory_sample():\n global DIAGNOSTIC_ROTATION\n import os,time')
bootstrap=replace_once(bootstrap,"('memory_current','/sys/fs/cgroup/memory.current')","('memory_stat','/sys/fs/cgroup/memory.stat'),('memory_current','/sys/fs/cgroup/memory.current')")
bootstrap=replace_once(bootstrap,'  for p in psutil.Process().children(recursive=True):',"  family=sorted(psutil.Process().children(recursive=True),key=lambda p:p.pid)\n  selected={family[(DIAGNOSTIC_ROTATION+i)%len(family)].pid for i in range(min(16,len(family)))} if family else set()\n  DIAGNOSTIC_ROTATION=(DIAGNOSTIC_ROTATION+16)%len(family) if family else 0\n  for p in family:")
needle="children.append({'pid':p.pid,'ppid':p.ppid(),'status':p.status(),'user_seconds':c.user,'system_seconds':c.system,'RSS_bytes':m.rss,'VMS_bytes':m.vms})"
bootstrap=replace_once(bootstrap,needle,needle+"\n    if MEMORY_ATTRIBUTION is not None and p.pid in selected:children[-1]['PSS_USS_sample']=MEMORY_ATTRIBUTION.process_snapshot(p.pid)")
bootstrap=replace_once(bootstrap,"values['descendants']=children;values['RSS_sum_double_counts_shared_pages']=True","values['descendants']=children;values['RSS_sum_double_counts_shared_pages']=True\n  values['PSS_USS_rotating_sample_max_processes']=16;values['PSS_USS_simultaneous_family_total_available']=False")
bootstrap=replace_once(bootstrap,"  candidate=load_native_candidate(t,out)","  candidate=load_native_candidate(t,out)\n  import importlib.util\n  global MEMORY_ATTRIBUTION\n  spec=importlib.util.spec_from_file_location('readonly_task_memory_attribution',candidate/'readonly_memory_attribution.py')\n  MEMORY_ATTRIBUTION=importlib.util.module_from_spec(spec);spec.loader.exec_module(MEMORY_ATTRIBUTION)")
for name,source in [('native-eight-rank-bootstrap.py',bootstrap),('collect_native_outputs.py',(N/'collect_native_outputs.py').read_text())]:
 ast.parse(source);save(P/name,source)
for name in files:
 if name.endswith('.py'):ast.parse((P/name).read_text(),feature_version=(3,8))
prep=dict(at=datetime.datetime.now().astimezone().isoformat(),asset=asset,package_path=str(pkg),complete_package_and_member_readback_passed=True,bootstrap_sha256=sha(P/'native-eight-rank-bootstrap.py'),collector_sha256=sha(P/'collect_native_outputs.py'),original_qualifier_sha256=sha(N/'qualify_eight_rank.py'),qualified_Linux_control=dict(path=str(proof),sha256=sha(proof)),scope='same both original sides one8rank optimizerstep each;batch6/rank,workers24/rank,prefetch2;zero-copy fingerprint plus read-only PSS/USS/cgroup diagnostics',original_admission_50GiB_is_not_model_peak_proof=True,new_specific_publication_and_model_retry_authority_required=True,publication_authorized=False,model_retry_authorized=False,remote_task_submitted=False,OOM_fixed=False,full_training_admitted=False)
save(P/'release-preparation.json',json.dumps(prep,indent=2)+'\n')
print(json.dumps({k:v for k,v in prep.items() if k!='asset'},indent=2));print('asset',asset['bytes'],asset['sha256'],len(asset['members']))
