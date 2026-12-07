"""Invoke original frozen native-v2 metadata admission on existing112 inputs."""
from pathlib import Path
import json,subprocess,shlex,base64
P=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import hashlib,json,sys,importlib.util,datetime,base64
base=Path('/home/lbin/rbf-independent-native-20261011');rows=[]
def sha(q):
 before=q.stat();raw=q.read_bytes();after=q.stat();assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 return hashlib.sha256(raw).hexdigest()
for seed in [1337,2027,3407]:
 roots=list(base.glob('seed'+str(seed)+'-input-*'));assert len(roots)==1
 root=roots[0];ckroot=list(root.glob('checkpoint-*'));assert len(ckroot)==1
 t=ckroot[0]/'training';inputs=root/'inputs';source=inputs/'source'
 plan=json.loads((t/'plan-before-updates.json').read_bytes());checkpoint=json.loads((t/'final/checkpoint.json').read_bytes())
 assert plan['source_sha256']==checkpoint['source_sha256']
 checked={}
 for name,pin in plan['source_sha256'].items():
  q=source/name;assert q.is_relative_to(source) and not q.is_symlink() and sha(q)==pin;checked[name]=pin
 manifest_path=inputs/'rows/manifest.json';admission_path=inputs/'row-admission.json';partition_path=inputs/'partition.json'
 assert sha(manifest_path)==plan['manifest_sha256']
 assert sha(admission_path)==plan['row_admission_sha256']
 assert sha(partition_path)==plan['partition_sha256']
 manifest=json.loads(manifest_path.read_bytes());proof=json.loads(admission_path.read_bytes());partition=json.loads(partition_path.read_bytes())
 sys.path.insert(0,str(source))
 # Prevent Python module caching from silently reusing another seed's source file.
 for n in list(sys.modules):
  if n=='tools' or n.startswith('tools.'):del sys.modules[n]
 from tools.event_track_v2x import v2v4real_identity_training_contract_native_v2 as contract
 from tools.event_track_v2x import v2v4real_identity_training_contract as original_contract
 assert Path(contract.__file__).resolve()==(source/'tools/event_track_v2x/v2v4real_identity_training_contract_native_v2.py').resolve()
 assert Path(original_contract.__file__).resolve()==(source/'tools/event_track_v2x/v2v4real_identity_training_contract.py').resolve()
 roles=contract.admitted_roles(manifest,proof,partition,seed,sha(manifest_path))
 assert [r['sequence_id'] for r in roles['fit']]==plan['fit_sequences']
 assert [r['sequence_id'] for r in roles['holdout']]==plan['holdout_sequences']
 assert manifest['provenance']['native_class_scope']==['vehicle']
 assert manifest['provenance']['network_class_slot_mapping']=={'car':'vehicle'}
 role_counts={}
 for role,records in roles.items():
  role_counts[role]=dict(sequences=len(records),nodes=sum(r['nodes'] for r in records),cross_source_positive_parent_edges=sum(r['cross_source_positive_parent_edges'] for r in records),temporal_positive_parent_edges=sum(r['temporal_positive_parent_edges'] for r in records))
  assert role_counts[role]['cross_source_positive_parent_edges']>0 and role_counts[role]['temporal_positive_parent_edges']>0
 rows.append(dict(seed=seed,frozen_training_source_files_current_SHA_verified=len(checked),source_sha256=checked,manifest=dict(path=str(manifest_path),sha256=sha(manifest_path)),row_admission=dict(path=str(admission_path),sha256=sha(admission_path)),partition=dict(path=str(partition_path),sha256=sha(partition_path)),original_frozen_native_v2_admitted_roles_passed=True,role_counts=role_counts,independent_causal_parent_and_target_proof_fields_preserved=True,declared_native_class_scope=manifest['provenance']['native_class_scope'],network_slot_mapping=manifest['provenance']['network_class_slot_mapping'],legacy_row_protocol_evaluation_class=manifest['row_protocol'].get('evaluation_class'),legacy_row_protocol_class_scope=manifest['row_protocol'].get('class_scope'),physical_identity_continuity_verified=manifest['provenance']['physical_identity_continuity_verified'],upstream_sequence_isolated=manifest['provenance']['upstream_sequence_isolated'],all_shard_payloads_rehashed_this_turn=False,raw_labels_or_targets_recomputed_this_turn=False))
 sys.path.pop(0)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),models=rows,original_native_v2_input_role_functions_unmodified=True,source_metadata_and_role_gate_passed_for_all3=True,original_scope_and_independence_limitations_retained=True,current_raw_shard_or_GT_reverification=False,full_C_accepted=False,full_A_K_complete=False,new_training_or_model_execution=False,Mac_computation=False)
raw=(json.dumps(result,indent=2)+'\n').encode();out=base/'three-existing-native-frozen-input-role-reconciliation-20261101.json';assert not out.exists();out.write_bytes(raw)
print(json.dumps(dict(result=result,proof_remote_path=str(out),proof_bytes=len(raw),proof_sha256=hashlib.sha256(raw).hexdigest(),source_base64=base64.b64encode(raw).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=45)
with (P/'V2V-existing-frozen-input-roles-execution-20261101.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout);out=P/'V2V-existing-frozen-input-roles-proof-readback-20261101';out.mkdir()
with (out/'original-remote-reconciliation.json').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
verify="import json,sys,base64,hashlib;p=json.load(sys.stdin);raw=base64.b64decode(p['data'],validate=True);assert len(raw)==p['bytes'] and hashlib.sha256(raw).hexdigest()==p['sha256'];print(json.dumps(dict(all_saved_metadata_bytes_SHA_rechecked_on112=True,bytes=len(raw),sha256=p['sha256'],Mac_computation=False)))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(data=base64.b64encode((out/'original-remote-reconciliation.json').read_bytes()).decode(),bytes=result['proof_bytes'],sha256=result['proof_sha256'])),capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr
with (out/'complete-metadata-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
print(json.dumps(dict(proof_remote_path=result['proof_remote_path'],proof_sha256=result['proof_sha256'],models=[dict(seed=r['seed'],verified_source_files=r['frozen_training_source_files_current_SHA_verified'],role_counts=r['role_counts']) for r in result['result']['models']],all_saved_metadata_SHA_passed=True,full_C_accepted=False,new_training_or_model_execution=False)))
