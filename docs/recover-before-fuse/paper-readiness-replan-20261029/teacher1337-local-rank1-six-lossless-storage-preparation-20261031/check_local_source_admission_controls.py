"""Actual local receipt/metadata and mutation rejection; no source payload reads."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('strict_local_source',P/'local_original_source_admission.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
manifest=json.loads((P/'six-source-bound-storage-preparation.json').read_bytes());col=m.load(manifest['qualified_local_source']);checks=[]
for r in manifest['entries']:
 prep=m.load(r['preparation']);out=m.admit_source(prep,col);assert len(out)==7 and r['all_non_source_shape_storage_logic_AST_equal'];checks.append(r['sequence']+' actual original local source accepted')
base=m.load(manifest['entries'][0]['preparation'])
mutations=[('wrong_seed',lambda p,c:p.update(seed=3407)),('wrong_sequence',lambda p,c:p.update(sequence='0037')),('wrong_events',lambda p,c:p.update(events=p['events']+1)),('wrong_factors',lambda p,c:p.update(expected_factor_rows_not_executed=p['expected_factor_rows_not_executed']+1)),('wrong_task',lambda p,c:p.update(source_task='other')),('wrong_rank',lambda p,c:c.update(rank=0)),('wrong_format',lambda p,c:p.update(source_receipt_format='old_SSH_shape')),('missing_archive_checks',lambda p,c:c.update(original49_member_names_types_sizes_and_directories_checked=False)),('missing_disk_SHA',lambda p,c:c.update(all_original42_stream_and_independent_disk_SHA_receipts_verified=False)),('missing_registered_identity',lambda p,c:c.update(registered_artifact_before_after_passed=False)),('numeric_claim',lambda p,c:c.update(numeric_execution=True)),('wrong_member_SHA',lambda p,c:c['files'][0].update(sha256='0'*64)),('duplicate_member',lambda p,c:c['files'].__setitem__(0,c['files'][1])),('changed_selected_file',lambda p,c:p['original_files'][0].update(bytes=0)),('wrong_database',lambda p,c:p['database'].update(sha256='0'*64))]
for name,fn in mutations:
 prep,c=copy.deepcopy((base,col));fn(prep,c)
 try:m.admit_source(prep,c)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError('invalid source admitted '+name)
x=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),source_preparation_only=True,large_original_payloads_opened=False,SSH_ClearML_or_numeric_calls=0,source_admission_SHA=hashlib.sha256((P/'local_original_source_admission.py').read_bytes()).hexdigest(),six_unchanged_storage_body_AST_proofs=True,actual_storage_attempts_started=0)
with (P/'local-source-admission-controls.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
