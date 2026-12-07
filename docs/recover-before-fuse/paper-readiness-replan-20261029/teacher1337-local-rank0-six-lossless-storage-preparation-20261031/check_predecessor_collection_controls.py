"""Pure terminal metadata boundary checks; no payload or storage execution."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('held_rank0_storage_controller',P/'advance_one_local_storage_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
pin=lambda name:dict(path=name,bytes=1,sha256='a'*64)
row=dict(sequence='0022',preparation=pin('prep'))
prep=dict(source_task='da292c8e4a084b689f8b1daedbc42cbd',database=dict(bytes=42,sha256='b'*64))
result=dict(kind='completed_local_storage_source_bound_final_readback_v1',source_preparation=row['preparation'],seed=1337,sequence='0022',source_task=prep['source_task'],original_source_SHA='b'*64,original_source_bytes=42,full_stored_and_decoded_SHA_reread_on_terminal_collection=True,all_schema_witness_key_order_and_original_witness_bytes_verified=True,storage_fidelity_only=True,all_original_and_intermediate_files_preserved=True,new_numerical_acceptance=False,source_transfer=False,full_teacher_or_A_K_complete=False,qualified_file_stat_identities={name:[1,2,3,4,5] for name in ['original','compact','stored']},**{k:pin(k) for k in ['original_complete_receipt','independent_byte_and_typed_table_receipt','sealed_readback','actual_exit']})
allowed={k:pin(k) for k in ['original_complete_receipt','independent_byte_and_typed_table_receipt','sealed_readback','actual_exit']}
def reader(x):
 assert x==allowed[x['path']]
 return dict(exit_code=0)
def identity(x):
 assert x in result['qualified_file_stat_identities']
 return [1,2,3,4,5]
assert m.validate_predecessor_collection(row,prep,result,reader,identity)
checks=['full original terminal shape accepted']
mutations=[('wrong_kind',lambda r:r.update(kind='partial')),('wrong_preparation',lambda r:r['source_preparation'].update(sha256='0'*64)),('wrong_seed',lambda r:r.update(seed=3407)),('wrong_sequence',lambda r:r.update(sequence='0000')),('wrong_source_task',lambda r:r.update(source_task='other')),('wrong_original_SHA',lambda r:r.update(original_source_SHA='0'*64)),('wrong_original_size',lambda r:r.update(original_source_bytes=43)),('stored_decoded_not_verified',lambda r:r.update(full_stored_and_decoded_SHA_reread_on_terminal_collection=False)),('witness_not_verified',lambda r:r.update(all_schema_witness_key_order_and_original_witness_bytes_verified=False)),('wrong_scope',lambda r:r.update(storage_fidelity_only=False)),('data_not_preserved',lambda r:r.update(all_original_and_intermediate_files_preserved=False)),('numeric_claim',lambda r:r.update(new_numerical_acceptance=True)),('source_transfer_claim',lambda r:r.update(source_transfer=True)),('full_teacher_claim',lambda r:r.update(full_teacher_or_A_K_complete=True)),('changed_source_receipt',lambda r:r['original_complete_receipt'].update(sha256='0'*64)),('changed_seal',lambda r:r['sealed_readback'].update(sha256='0'*64)),('missing_file_identities',lambda r:r.update(qualified_file_stat_identities={})),('changed_file_identity',lambda r:r['qualified_file_stat_identities']['original'].__setitem__(1,99))]
for name,mutate in mutations:
 r=copy.deepcopy(result);mutate(r)
 try:m.validate_predecessor_collection(row,prep,r,reader,identity)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError(name+' incorrectly accepted')
x=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),actual_storage_attempts_started=0,source_payloads_or_experiments_or_network_not_called=True,controller_SHA=hashlib.sha256((P/'advance_one_local_storage_once.py').read_bytes()).hexdigest())
with (P/'predecessor-terminal-controls.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
