"""Stage small frozen sources; reuse verified existing112 inputs by hardlink."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse');V=B/'V2V-independent-raw-context-inputs-20261023'
names=['v2v_database_admission_configuration_fix_candidate.py','verify_persistent_factors_configuration_fix_candidate.py','run_frozen_semantic_check.py','full81-original-execution-units-20261024/execution-units.json','full81-collected-20261024T0134/collection-receipt.json','full81-collected-20261024T0134/independent-join.json','full81-collected-20261024T0134/report-index.json','persistent-oracle-bindings-20261024/manifest.json','ubuntu26-full-replay-20261025/verify_collected_case_provenance_fix_candidate.py','unrestricted-112-candidate/verify_raw_context.py','unrestricted-112-candidate/input_paths.py','bound-inputs-local-plan/input-index.json','join_persistent_full81_provenance_paths_candidate.py']
files={str((V/n).relative_to(B)):base64.b64encode((V/n).read_bytes()).decode() for n in names}
manifest=json.loads((V/'persistent-oracle-bindings-20261024/manifest.json').read_bytes())
for record in manifest['sources'].values():
 q=Path(record['path']);files[str(q.relative_to(B))]=base64.b64encode(q.read_bytes()).decode()
remote=r'''
from pathlib import Path
import sys,json,hashlib,base64,os,subprocess,datetime
p=json.load(sys.stdin);B=Path('/Volumes/Data/test/recover-before-fuse');root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');ns=root/'namespace';V=B/'V2V-independent-raw-context-inputs-20261023';hostV=ns/V.relative_to(B)
marker=root/'original-six-source-namespace-preparation.once.json';assert not marker.exists();marker.write_text(json.dumps(dict(numeric_attempt_consumed=False,original_files_not_modified=True)))
for name,b64 in p['files'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts;dest=ns/rel;raw=base64.b64decode(b64,validate=True);assert len(raw)<8*1024**2;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert dest.read_bytes()==raw
 else:dest.write_bytes(raw)
rawroot=Path('/home/lbin/rbf-v2v-raw-context-20261024T000143');relocation=json.loads((rawroot/'relocation.json').read_bytes());linked=[]
def link(old,src,digest):
 old=Path(old);assert old.is_relative_to(B);dest=ns/old.relative_to(B);assert not src.is_symlink() and src.is_file();st=src.stat();h=hashlib.sha256()
 with src.open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 end=src.stat();assert (st.st_ino,st.st_size,st.st_mtime_ns)==(end.st_ino,end.st_size,end.st_mtime_ns) and h.hexdigest()==digest
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert os.path.samefile(src,dest) or hashlib.sha256(dest.read_bytes()).hexdigest()==digest
 else:os.link(src,dest)
 linked.append(dict(canonical=str(old),existing_source=str(src),bytes=st.st_size,sha256=digest))
for old,row in relocation['files'].items():
 if not Path(old).is_relative_to(B):continue
 if str(old).endswith('qualification-outputs.tar.gz') and not str(old).endswith('978a8148efe5496fa1f785a5652cec60/qualification-outputs.tar.gz'):continue
 link(old,Path(row['path']),row['sha256'])
ck=rawroot/'seed1337/metadata/checkpoint/checkpoint.json'
link(V/'packaged-runtime-admission-standalone-20261024/seed1337/checkpoint/checkpoint.json',ck,'555933fe561286b8cfeeda138f55aa49cdd19f718ea1783c2ed7700497f8c18b')
link(B/'source-freezes/rbf-joint-identity-full-independent-numpy-v1-20261001/verify.py',rawroot/'seed1337/metadata/independent/reference.py','cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4')
code=r"""
from pathlib import Path
import importlib.util,json,sys,hashlib,numpy
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023');f=V/'ubuntu26-full-replay-20261025/verify_collected_case_provenance_fix_candidate.py'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='99336fea75795b30cb0d1fb2195cc18c67723c34bd3905f3eabe171fd97fb885'
spec=importlib.util.spec_from_file_location('original_case_source_driver',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.require_frozen_inputs();u,ck,source,binding,case=m.select_case(6)
assert (u['seed'],u['events'],u['expected_original_factor_rows'])==(1337,304,38754)
spec=importlib.util.spec_from_file_location('original_raw_admission',V/'v2v_database_admission_configuration_fix_candidate.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)
join,keys=raw.require_complete_collection(V/'full81-collected-20261024T0134','e89fe94e7e40fb211818ecdfdb959420ccfb3bc36e634131213ed9b4ea22fcbc','13152aaeafec80933be1f9be29961928ff93da8995953122da3aebc5ae09d96e','d568d61454c5458be98273ae3a82003782cc6cbd4fbbb3b33eb5e2034d5f84d3')
spec=importlib.util.spec_from_file_location('original_semantic_driver',V/'run_frozen_semantic_check.py');semantic=importlib.util.module_from_spec(spec);spec.loader.exec_module(semantic)
for kind in ['structure','causal','fresh_state','conditional_action_search']:semantic.prepare(kind,'c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b')
m.require_frozen_inputs();print(json.dumps(dict(original_case6_source_and_checkpoint_binding_passed=True,original_full81_raw_collection_membership_and_SHA_passed=True,original_all_four_semantic_oracles_imported=True,NumPy=numpy.__version__,numeric_or_model_executed=False,new_resource_limits=False,cached_fresh_state_Mac_entry_not_executed_or_masked=True,complete_Linux_independent_controller_or_numeric_qualification=False)))
"""
cmd=['docker','run','--name','rbf-unit6-original-six-source-import-preflight-20261101','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B)+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,capture_output=True);(root/'original-six-source-preflight.stdout.log').write_bytes(r.stdout);(root/'original-six-source-preflight.stderr.log').write_bytes(r.stderr)
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),linked_existing_inputs=linked,new_dataset_payload_copy_bytes=0,namespace_mounted_readonly_for_source_preflight=True,numeric_or_model_executed=False,production_attempt_consumed=False,complete_independent_runtime_route_qualified=False)
q=root/'original-six-source-namespace-preflight.json';b=(json.dumps(proof,indent=2)+'\n').encode();q.write_bytes(b);print(json.dumps(dict(proof=proof,remote_full_proof=str(q),remote_full_proof_SHA256=hashlib.sha256(b).hexdigest())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(files=files)),capture_output=True,text=True,timeout=180)
with (D/'unit6-original-six-source-stage-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f,indent=2)
assert r.returncode==0,r.stderr
with (D/'unit6-original-six-source-namespace-preflight.json').open('x') as f:f.write(r.stdout+'\n')
d=json.loads(r.stdout);print(json.dumps({k:v for k,v in d['proof'].items() if k!='linked_existing_inputs'}))
