"""Assemble verified existing112 source/evidence identities without new payload copies.
Only the frozen final bridge source is transported; existing files are hardlinked
into a fresh read-only Docker namespace. No final reports or cohort are admitted.
"""
from pathlib import Path
import base64,datetime,json,shlex,subprocess
D=Path(__file__).absolute().parent;P=D.parent;E=P/'teacher3407-3090-optimized-restart-20261029';C=P/'teacher3407-terminal-collector-no-Mac-preflight-20261101'
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,os,shutil,subprocess,datetime
p=json.load(sys.stdin);B=Path('/Volumes/Data/test/recover-before-fuse');prior=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl');mirror=Path('/home/lbin/rbf-teacher3407-five-scope-evidence-mirror-20261101');root=Path('/home/lbin/rbf-teacher3407-final-sixscope-namespace-20261101');assert not root.exists() and shutil.disk_usage(root.parent).free>2*1024**3
receipt=(mirror/'receipt.json').read_bytes();assert hashlib.sha256(receipt).hexdigest()=='d2b04c44e7b2e13fdfcbaa5498478a1198369362474fbe77c0a0e2b5c3534bd0';receipt=json.loads(receipt)
combined={};sources={};duplicates=[]
def add(rel,reference,source):
 rel=Path(rel);assert not rel.is_absolute() and '..' not in rel.parts;r={k:reference[k] for k in ('bytes','sha256')}
 if str(rel) in combined:assert combined[str(rel)]==r;duplicates.append(str(rel))
 else:combined[str(rel)]=r;sources[str(rel)]=source
for rel,r in p['prior_pins'].items():add(rel,r,prior/rel)
for row in receipt['files']:
 r=row['reference'];add(Path(r['path']).relative_to(B),r,Path(row['mirrored_path']))
for rel,r in combined.items():
 q=sources[rel];assert q.is_file() and not any(x.is_symlink() for x in (q,*q.parents)) and q.stat().st_size==r['bytes'];assert hashlib.sha256(q.read_bytes()).hexdigest()==r['sha256']
root.mkdir();namespace=root/'namespace';namespace.mkdir();work=root/'qualification';work.mkdir();(work/'tmp').mkdir();(work/'out').mkdir()
for rel,r in combined.items():
 q=namespace/rel;q.parent.mkdir(parents=True,exist_ok=True);os.link(sources[rel],q);assert q.stat().st_ino==sources[rel].stat().st_ino and q.stat().st_dev==sources[rel].stat().st_dev
bridge=base64.b64decode(p['bridge'],validate=True);assert hashlib.sha256(bridge).hexdigest()=='272b0b616c0f1772b70d66fc856585a7af3d92efe272be966461e5cd07773b11';dest=namespace/p['bridge_relative'];assert not dest.exists();dest.write_bytes(bridge);combined[p['bridge_relative']]=dict(bytes=len(bridge),sha256=hashlib.sha256(bridge).hexdigest())
helper_path=Path('/tmp/rbf-original46-five-reader-first-5loa12ba/original_file_metadata_transport.py');helper=helper_path.read_bytes();assert hashlib.sha256(helper).hexdigest()=='d6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf';(work/'original_file_metadata_transport.py').write_bytes(helper)
(root/'source-inventory.json').write_text(json.dumps(combined,indent=2)+'\n')
probe=r"""
from pathlib import Path
import sys,importlib.util,json,hashlib
B=Path('/Volumes/Data/test/recover-before-fuse');P=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029';E=P/'teacher3407-3090-optimized-restart-20261029'
sys.path.insert(0,str(E));spec=importlib.util.spec_from_file_location('unchanged_final46_bridge',E/'join_optimized_targets_source_aware_five_scopes_v2.py');bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
assert callable(bridge.main) and callable(bridge.full_coverage) and callable(bridge.validate_completed_target_join)
print(json.dumps(dict(original_full_bridge_import_passed=True,original_full_bridge_main_executed=False)))
"""
(work/'probe.py').write_text(probe);image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';name='rbf-final-sixscope-namespace-preflight-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
command=['docker','run','--name',name,'--read-only','--network','none','--mount','type=bind,src='+str(namespace)+',dst='+str(B)+',readonly','--mount','type=bind,src='+str(work)+',dst=/check','--mount','type=bind,src='+str(work/'out')+',dst='+str(B/'namespace-qualification-output'),'-e','TMPDIR=/check/tmp','--entrypoint','python',image,'-B','-c',"import subprocess,sys;subprocess.run([sys.executable,'-B','/check/probe.py'],check=True);subprocess.run([sys.executable,'-B',"+repr(str(B/p['joiner_relative']))+",'--preflight-only','--output',"+repr(str(B/'namespace-qualification-output/source-families'))+"],check=True)"]
(root/'preflight-start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),args=command),indent=2));r=subprocess.run(command,capture_output=True,text=True);(root/'stdout.log').write_text(r.stdout);(root/'stderr.log').write_text(r.stderr);(root/'exit.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode),indent=2))
proof=dict(kind='teacher3407_combined_final_sixscope_namespace_qualification',at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_root=str(root),namespace=str(namespace),source_inventory_sha256=hashlib.sha256((root/'source-inventory.json').read_bytes()).hexdigest(),verified_unique_files=len(combined),verified_namespace_bytes=sum(x['bytes'] for x in combined.values()),existing_file_references_hardlinked_without_payload_copy=len(sources),existing_file_reference_collision_identities_checked=len(duplicates),frozen_bridge_sha256=hashlib.sha256(bridge).hexdigest(),source_families_checked_with_zero_new_target_reports=True,original_full_five_reader_qualification_reused_SHA256='9048e8780d883b0d1d37c33bd9a8b00be692fa004c930e5ccc1c0931cf186172',final_completed_task_collection_executed=False,original_final46_bridge_main_executed=False,full_teacher_qualified=False,priority_training_admitted=False,original_model_or_numeric_oracles_recomputed=False)
(root/'namespace-qualification.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof));raise SystemExit(r.returncode)
'''
marker=D/'namespace-first-once-start.json';assert not marker.exists();initial=json.loads((C/'preflight-result.json').read_text());bound=json.loads((C/'bound-original-inputs-result.json').read_text());pins=dict(initial['source_files']);pins.update(bound['added_sources']);rel=E.absolute().relative_to(Path('/Volumes/Data/test/recover-before-fuse'))
payload=dict(prior_pins=pins,bridge=base64.b64encode((E/'join_optimized_targets_source_aware_five_scopes_v2.py').read_bytes()).decode(),bridge_relative=str(rel/'join_optimized_targets_source_aware_five_scopes_v2.py'),joiner_relative=str(rel/'join_optimized_source_bound_reports.py'))
with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),only_source_namespace_setup=True,automatic_retry=False),f,indent=2)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=120)
with (D/'namespace-first-remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,stdout=r.stdout),f,indent=2)
assert r.returncode==0,r.stderr;proof=json.loads(r.stdout)
with (D/'namespace-qualification.json').open('x') as f:json.dump(proof,f,indent=2)
print(json.dumps(proof))
