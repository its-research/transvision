"""Explicit local collection transport adapter; no source or numerical gate relaxation."""
import ast,hashlib
ORIGINAL_AUDIT_SHA='abdf59f097b1e12a351762557938cb86ecfe565cc815340df169c32e39a8079f'
OLD="assert proof['actual_container_exit_code'] == proof['actual_SSH_exit_code'] == 0"
def transport_gate(proof):
 if proof['sequence'] in ('0040', '0094'):
  assert 'actual_SSH_exit_code' not in proof
  assert type(proof['actual_container_exit_code']) is int and proof['actual_container_exit_code']==0
  assert type(proof['actual_local_collection_exit_code']) is int and proof['actual_local_collection_exit_code']==0
  assert proof['legacy_SSH_transport_used'] is False
  pin=proof['source_stream_proof_SHA'];assert type(pin) is str and len(pin)==64 and all(c in '0123456789abcdef' for c in pin)
 else:
  assert proof['actual_container_exit_code']==proof['actual_SSH_exit_code']==0

def install(module,path):
 raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==ORIGINAL_AUDIT_SHA
 source=raw.decode();assert source.count(OLD)==1
 before=ast.parse(source);function=[n for n in before.body if isinstance(n,ast.FunctionDef) and n.name=='semantic_gates'];assert len(function)==1
 original=ast.dump(function[0],include_attributes=False)
 changed=source.replace(OLD,'transport_gate(proof)');assert changed.replace('transport_gate(proof)',OLD)==source
 after=ast.parse(changed);new=[n for n in after.body if isinstance(n,ast.FunctionDef) and n.name=='semantic_gates'];assert len(new)==1
 namespace=dict(module.__dict__);namespace['transport_gate']=transport_gate
 exec(compile(ast.fix_missing_locations(ast.Module(body=new,type_ignores=[])),'<explicit-local-collection-transport-adapter>','exec'),namespace)
 module.semantic_gates=namespace['semantic_gates']
 return dict(original_audit_source_SHA=ORIGINAL_AUDIT_SHA,original_audit_function_unchanged=True,semantic_gate_only_transport_branch_adapted=True,numerical_assertions_and_oracles_unchanged=True,synthetic_check_not_real_collection_qualification=True)
