"""Admit actual local source receipts; never invent SSH fields or numeric qualification."""
from pathlib import Path,PurePosixPath
import hashlib,json
NAMES={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'}
def ref(path):
 p=Path(path);assert p.is_file() and not any(q.is_symlink() for q in [p,*p.parents]);b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def admit_source(prep,col):
 assert prep['source_receipt_format']=='first_local_rank_original_source_materialization_collection_v1'
 assert col['kind']==prep['source_receipt_format'] and col['rank']==1
 assert col['source_task']==prep['source_task']=='da292c8e4a084b689f8b1daedbc42cbd' and prep['seed']==1337
 assert col['sequences']==['0001','0022','0035','0050','0068','0082'] and prep['sequence'] in col['sequences']
 assert col['all_original42_stream_and_independent_disk_SHA_receipts_verified'] and col['original49_member_names_types_sizes_and_directories_checked'] and col['registered_artifact_before_after_passed']
 assert col['source_transfer'] is col['numeric_execution'] is False and col['new_teacher_qualified_sequences']==0 and col['all_originals_preserved']
 full=load(col['materialization_complete_receipt']);exit=load(col['actual_exit']);prior=load(col['original_registered_member_receipt'])
 assert exit['exit_code']==0 and exit['complete_receipt_written']
 assert full['source_task']==prior['source_task']==col['source_task'] and full['sequences']==col['sequences']
 assert full['whole_archive_compressed_SHA']==prior['archive_sha256']==col['archive_sha256']
 assert full['whole_archive_compressed_bytes']==prior['archive_bytes']==col['archive_bytes']
 assert full['all42_original_member_stream_and_independent_disk_SHA_passed'] and full['registered_size_SHA_URL_before_after_passed'] and not full['numeric_execution']
 assert len(prior['files'])==len(full['files'])==len(col['files'])==42
 original={r['name']:r for r in prior['files']};materialized={r['name']:r for r in full['files']};assert len(original)==len(materialized)==42
 expected={}
 for r in col['files']:
  name=r['archive_member'];q=PurePosixPath(name);assert not q.is_absolute() and len(q.parts)==3 and q.parts[0]=='rank-1' and '..' not in q.parts and q.name in NAMES
  a,b=original[name],materialized[name];assert r['bytes']==a['bytes']==b['bytes'] and r['sha256']==a['sha256']==b['sha256'] and r['path']==b['path']
  if q.parts[1]==prep['sequence']:expected[name]={k:r[k] for k in ['archive_member','path','bytes','sha256']}
 assert len(expected)==7 and {PurePosixPath(x).name for x in expected}==NAMES
 assert list(expected.values())==prep['original_files']
 database=next(x for x in expected.values() if x['archive_member'].endswith('/sequence-0.sqlite'));assert database==prep['database']
 index=load(prep['source_model_index']);assert index['source_task']==col['source_task']
 row=next(r for r in index['rows'] if r['sequence']==prep['sequence']);assert row['rank']==1 and row['events']==prep['events'] and row['original_final_model_forward_rows']==prep['expected_factor_rows_not_executed']
 assert row['original_database_SHA']==database['sha256'] and row['original_database_bytes']==database['bytes']
 return expected
