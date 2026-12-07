from pathlib import Path,PurePosixPath
import datetime,gzip,hashlib,json,time
B=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected')
M=B/'compact-storage.json';assert hashlib.sha256(M.read_bytes()).hexdigest()=='a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
manifest=json.loads(M.read_bytes());assert manifest['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
expected={'rank-6/0032/audit.jsonl': {'bytes': 1096483878, 'sha256': '0f82fa34abc791b3ba145ce42349309512eeb0af1a2be4e1f06dbc7a54d104e7'}, 'rank-6/0032/plan.json': {'bytes': 18646, 'sha256': 'f771ac61871294a230d918a86490de198316245213c1a6d8d739e0595753de28'}, 'rank-6/0032/predictions.jsonl': {'bytes': 21845412, 'sha256': '7c424ca42e7fdaa02ddb3c73a60a816fc522db06213cea49b639644e374cf27b'}, 'rank-6/0032/receipt.json': {'bytes': 843, 'sha256': 'd35b6ed335f24890ba3a0569bc217a9c2eb220061f5f7e6420853571d6b15126'}, 'rank-6/0032/resources.json': {'bytes': 42869, 'sha256': 'ae0fca0f73dc0f6fb93561e21af8825a4421331ac81eaa11670d4d435f0e3538'}, 'rank-6/0032/sequence-0.sqlite': {'bytes': 5601808384, 'sha256': '1f9ae1dc2e269dc92e4d94271653b40451bb8f8537bb6c6ff3166889faf3c7b8'}, 'rank-6/0032/timings.json': {'bytes': 5743, 'sha256': '72a5f893db673aea1327d6ac7a8998e8e9f1694c78814933e4077fbb3bf2f300'}}
rows=[r for r in manifest['files'] if r['original_name'].startswith('rank-6/0032/')]
assert len(rows)==7 and {r['original_name'] for r in rows}==set(expected)
started=time.monotonic();proof=[]
for r in rows:
 assert (r['original_bytes'],r['original_sha256'])==(expected[r['original_name']]['bytes'],expected[r['original_name']]['sha256'])
 rel=PurePosixPath(r['stored_name']);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[:2]==('rank-6','0032')
 p=B/rel;assert p.is_file() and not any(t.is_symlink() for t in [p,*p.parents]);before=p.stat();assert before.st_size==r['stored_bytes']
 h=hashlib.sha256();stored=0
 with p.open('rb') as src:
  for block in iter(lambda:src.read(1024**2),b''):h.update(block);stored+=len(block)
 if r['encoding']=='shared_witness_sqlite_v2+gzip':
  assert h.hexdigest()==r['stored_sha256']
  sr=B/r['storage_receipt'];assert hashlib.sha256(sr.read_bytes()).hexdigest()=='e3f1b1e90354b7c30b78e0a3c3ced2e1f29bf3940e5281666b89356186fec555'
  storage=json.loads(sr.read_bytes());assert storage['source_sha256']==r['original_sha256'] and storage['source_bytes']==r['original_bytes']
  assert storage['output_sha256']==r['decoded_sha256']=='e5722dc74b3b2d8d95efa5bd911d620245ffa1883c9f33ac81aef4d893c95aad'
  assert storage['output_bytes']==r['decoded_bytes']==1460817920 and storage['witnesses']==21861
  assert len(storage['tables'])==559 and storage['all_witness_raw_bytes_equal'] is True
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
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0032','rank':6,'task_id':'da292c8e4a084b689f8b1daedbc42cbd','current_seven_stored_members_and_decoded_SHA_passed':True,'members':proof,'stored_member_bytes_total':sum(r['stored_bytes'] for r in proof),'source_raw_payload_bytes':sum(r['source_bytes'] for r in proof),'new_source_files_copied':0,'new_scratch_database_materialized':False,'existing_independent_storage_proof_reused_for_same_bytes':True,'old_storage_proof_witnesses':21861,'old_storage_proof_typed_tables':559,'wall_seconds':time.monotonic()-started,'numeric_teacher_oracles_executed':False,'resource_caps_added':False,'source_data_deleted':False,'full46_accepted':False}))
