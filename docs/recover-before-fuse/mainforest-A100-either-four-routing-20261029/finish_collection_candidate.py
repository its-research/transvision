"""Update only the final collector's worker/UUID source binding, without running it."""
from pathlib import Path
import ast
import hashlib
import json
from build_candidate import BASE, OUT, replace_once, sha

HELPER='''
def validate_collected_worker(task_id,resources):
 front='10.100.34.18-A100:gpu0,1,2,3';rear='10.100.34.18-A100:gpu4,5,6,7';eight='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
 groups={front:TEACHER_GPU_IDS,rear:GPU_IDS}
 selected=resources['selected_worker'];assert selected in groups
 reserved=rear if selected==front else front
 assert resources['reserved_A100_worker']==reserved
 assert resources['legacy_teacher_reserved_field_role']=='opposite_A100_group_reservation_not_current_teacher_binding'
 assert {canonical(x) for x in resources['reserved_A100_physical_UUIDs']}==groups[reserved]
 rows=resources['observed_A100_workers'];assert len(rows)==3
 observed={r['worker']:r['task'] for r in rows};assert set(observed)=={front,rear,eight}
 assert observed[selected]==task_id and not observed[reserved] and not observed[eight]
 return groups[selected],groups[reserved]
'''
old=(BASE/'verify_split_full46_scope.py').read_text()
assert sha(old.encode())=='3fad4eab8166becbfff452033e23a617234d734f0e0161fc633fd14f5a3bf494'
new=replace_once(old,'def verify_collected(*,',HELPER+'\ndef verify_collected(*,')
new=replace_once(new,' assert actual==GPU_IDS and teacher==TEACHER_GPU_IDS and not actual.intersection(teacher)',' expected_ids,reserved_ids=validate_collected_worker(task_id,resources)\n assert actual==expected_ids and teacher==reserved_ids and not actual.intersection(teacher)')
new=replace_once(new," observed={r['worker']:r['task'] for r in resources['observed_A100_workers']}\n assert observed['10.100.34.18-A100:gpu4,5,6,7']==task_id and observed['10.100.34.18-A100:gpu0,1,2,3'] in (None,'832a23d19dec4ddab3aa07963e5f6b27')\n assert not observed['10.100.34.18-A100:gpu0,1,2,3,4,5,6,7']\n",'')
path=BASE/'verify_split_either_four_full46_scope_20261029.py'
with path.open('x') as f:f.write(new)
collector=BASE/'collect_split_either_four_outputs_20261029.py'
prior=collector.read_text()
updated=prior.replace("verify_split_full46_scope.py'","verify_split_either_four_full46_scope_20261029.py'").replace('3fad4eab8166becbfff452033e23a617234d734f0e0161fc633fd14f5a3bf494',sha(new.encode())).replace('from verify_split_full46_scope import verify_collected','from verify_split_either_four_full46_scope_20261029 import verify_collected')
assert updated!=prior
collector.write_text(updated)
compile(new,str(path),'exec');compile(updated,str(collector),'exec')
before={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)}
after={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(new).body if isinstance(n,ast.FunctionDef)}
assert [k for k in before if before[k]!=after[k]]==['verify_collected']
marker=" assert resources['added_CPU_RAM_limits'] is False"
assert old[old.index(marker):]==new[new.index(marker):], 'all numerical collection and aggregate checks must be byte-identical'
report=json.loads((OUT/'candidate-preparation.json').read_text())
report['initial_collector_sha256']=sha(prior.encode())
report['collection_changed_only_worker_and_UUID_source_binding']=True
report['all_numerical_collection_and_aggregate_checks_byte_identical']=True
report['files']=[dict(path=r['path'],sha256=sha(Path(r['path']).read_bytes())) for r in report['files']]+[dict(path=str(path),sha256=sha(path.read_bytes()))]
with (OUT/'candidate-complete-preparation.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'collector_sha256':sha(collector.read_bytes()),'verifier_sha256':sha(path.read_bytes()),'numerical_collection_body_byte_identical':True}))
