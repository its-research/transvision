from pathlib import Path,PurePosixPath
import datetime,gzip,hashlib,json,time
B=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected')
M=B/'compact-storage.json';assert hashlib.sha256(M.read_bytes()).hexdigest()=='a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
manifest=json.loads(M.read_bytes());assert manifest['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
expected={'rank-6/0047/audit.jsonl': {'bytes': 897379852, 'sha256': '9a25c58645f38edd49a6f10ab3b87342e6b9b04c1e74b0f18441ccfedbe743d8'}, 'rank-6/0047/plan.json': {'bytes': 18646, 'sha256': '9940fde20a03b50501fb16e5ae678e9ec8b408607bdf504dda12db69f674ebde'}, 'rank-6/0047/predictions.jsonl': {'bytes': 13181494, 'sha256': 'f8b808a249856e0855df3286e8798d08a787d9a7141010ea4266d9ff33ee9dd0'}, 'rank-6/0047/receipt.json': {'bytes': 843, 'sha256': '670c5e1b7eb9bb7f6626c532240c9e2c449f8a5492383ef57bf272d32e298e72'}, 'rank-6/0047/resources.json': {'bytes': 30677, 'sha256': '4fe079c6fbccff6aee89a7b4a8bf1ba72e082113eef69e4c9d6eeb5afcb9bd2d'}, 'rank-6/0047/sequence-0.sqlite': {'bytes': 6505820160, 'sha256': '81ca8de54da01b9b00595fe4f6926648fb7abf6e74ad0d078c2989c48fdaf724'}, 'rank-6/0047/timings.json': {'bytes': 5763, 'sha256': '937d0a212eb87a8afb0bf7764ed6a630f6a62f3c207e157d9648a65bf37fa377'}}
rows=[r for r in manifest['files'] if r['original_name'].startswith('rank-6/0047/')]
assert len(rows)==7 and {r['original_name'] for r in rows}==set(expected)
started=time.monotonic();proof=[]
for r in rows:
 assert (r['original_bytes'],r['original_sha256'])==(expected[r['original_name']]['bytes'],expected[r['original_name']]['sha256'])
 rel=PurePosixPath(r['stored_name']);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[:2]==('rank-6','0047')
 p=B/rel;assert p.is_file() and not any(t.is_symlink() for t in [p,*p.parents]);before=p.stat();assert before.st_size==r['stored_bytes']
 h=hashlib.sha256();stored=0
 with p.open('rb') as src:
  for block in iter(lambda:src.read(1024**2),b''):h.update(block);stored+=len(block)
 if r['encoding']=='shared_witness_sqlite_v2+gzip':
  assert h.hexdigest()==r['stored_sha256']
  sr=B/r['storage_receipt'];assert hashlib.sha256(sr.read_bytes()).hexdigest()=='b9551834e16afee014cb04d3ed653f3f6d9a672254b856b7ee79be43d48dc3c4'
  storage=json.loads(sr.read_bytes());assert storage['source_sha256']==r['original_sha256'] and storage['source_bytes']==r['original_bytes']
  assert storage['output_sha256']==r['decoded_sha256']=='2ab56df42dbfccc8ff576bfe866e899524d6e143615180389fc31031ffcad6aa'
  assert storage['output_bytes']==r['decoded_bytes']==1243869184 and storage['witnesses']==16331
  assert len(storage['tables'])==394 and storage['all_witness_raw_bytes_equal'] is True
  assert storage['original_database_byte_identity'] is False
  wanted_bytes,wanted_SHA=r['decoded_bytes'],r['decoded_sha256']
 else:
  assert r['encoding'] in ('identity','gzip');wanted_bytes,wanted_SHA=r['original_bytes'],r['original_sha256']
 decoded=hashlib.sha256();count=0
 opener=gzip.open if r['encoding']!='identity' else open
 with opener(p,'rb') as src:
  for block in iter(lambda:src.read(1024**2),b''):
   count+=len(block);assert count<=wanted_bytes;decoded.update(block)
 assert count==wanted_bytes and decoded.hexdigest()==wanted_SHA
 after=p.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
 proof.append({'original_name':r['original_name'],'source_bytes':r['original_bytes'],'source_SHA':r['original_sha256'],'stored_name':r['stored_name'],'stored_bytes':stored,'current_stored_SHA':h.hexdigest(),'decoded_bytes':count,'current_decoded_SHA':decoded.hexdigest(),'SQLite_original_byte_identity':False if r['encoding']=='shared_witness_sqlite_v2+gzip' else True})
assert hashlib.sha256(M.read_bytes()).hexdigest()=='a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0047','rank':6,'task_id':'da292c8e4a084b689f8b1daedbc42cbd','current_seven_stored_members_and_decoded_SHA_passed':True,'members':proof,'stored_member_bytes_total':sum(r['stored_bytes'] for r in proof),'source_raw_payload_bytes':sum(r['source_bytes'] for r in proof),'new_source_files_copied':0,'new_scratch_database_materialized':False,'existing_independent_storage_proof_reused_for_same_bytes':True,'old_storage_proof_witnesses':16331,'old_storage_proof_typed_tables':394,'wall_seconds':time.monotonic()-started,'numeric_teacher_oracles_executed':False,'resource_caps_added':False,'source_data_deleted':False,'full46_accepted':False}))
