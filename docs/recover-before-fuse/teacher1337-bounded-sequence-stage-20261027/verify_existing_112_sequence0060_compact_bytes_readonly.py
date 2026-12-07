from pathlib import Path,PurePosixPath
import datetime,gzip,hashlib,json,time
B=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected')
M=B/'compact-storage.json';assert hashlib.sha256(M.read_bytes()).hexdigest()=='a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
manifest=json.loads(M.read_bytes());assert manifest['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
expected={'rank-6/0060/audit.jsonl': {'bytes': 1178591602, 'sha256': 'c7ec5a426b1630a8906194099be514082dcf22dc2abc267bae75db1a9e400565'}, 'rank-6/0060/plan.json': {'bytes': 18646, 'sha256': 'ff223f29249ba46447701a0ae04aba872c208da592db357531c4c6e63dc4b93a'}, 'rank-6/0060/predictions.jsonl': {'bytes': 111644272, 'sha256': '75f5f1d42035366057004d912645d8f31b73e1cf344e73566ba1f9ffa10e01bb'}, 'rank-6/0060/receipt.json': {'bytes': 843, 'sha256': '4bf1757fb9fc450564cdafffdb4c8b04a5612dde565d4057960b0f61ffdee359'}, 'rank-6/0060/resources.json': {'bytes': 50729, 'sha256': '06f1806805b42e7196c36d766a074491810b232f0653c548822f7df4264bfdb3'}, 'rank-6/0060/sequence-0.sqlite': {'bytes': 14728220672, 'sha256': '18e8902ab73455f7209e7db8dba76535640eafa6af9553a93a1c96bea4f20454'}, 'rank-6/0060/timings.json': {'bytes': 8478, 'sha256': 'cdb7cce9e33f9a6e4cea8ffa0db9e793df038ca87f58cc77a0a7f66d6a1b065e'}}
rows=[r for r in manifest['files'] if r['original_name'].startswith('rank-6/0060/')]
assert len(rows)==7 and {r['original_name'] for r in rows}==set(expected)
started=time.monotonic();proof=[]
for r in rows:
 assert (r['original_bytes'],r['original_sha256'])==(expected[r['original_name']]['bytes'],expected[r['original_name']]['sha256'])
 rel=PurePosixPath(r['stored_name']);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[:2]==('rank-6','0060')
 p=B/rel;assert p.is_file() and not any(t.is_symlink() for t in [p,*p.parents]);before=p.stat();assert before.st_size==r['stored_bytes']
 h=hashlib.sha256();stored=0
 with p.open('rb') as src:
  for block in iter(lambda:src.read(1024**2),b''):h.update(block);stored+=len(block)
 if r['encoding']=='shared_witness_sqlite_v2+gzip':
  assert h.hexdigest()==r['stored_sha256']
  sr=B/r['storage_receipt'];assert hashlib.sha256(sr.read_bytes()).hexdigest()=='4e5fad536335ec8771218695f092e9d31db4eab8432f94bc583f78d327e38a47'
  storage=json.loads(sr.read_bytes());assert storage['source_sha256']==r['original_sha256'] and storage['source_bytes']==r['original_bytes']
  assert storage['output_sha256']==r['decoded_sha256']=='fe4312cb7f20235d54f3ffd1fb2597b1c60f611815c0b5d81890e62adcc9850b'
  assert storage['output_bytes']==r['decoded_bytes']==2073169920 and storage['witnesses']==18330
  assert len(storage['tables'])==664 and storage['all_witness_raw_bytes_equal'] is True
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
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0060','rank':6,'task_id':'da292c8e4a084b689f8b1daedbc42cbd','current_seven_stored_members_and_decoded_SHA_passed':True,'members':proof,'stored_member_bytes_total':sum(r['stored_bytes'] for r in proof),'source_raw_payload_bytes':sum(r['source_bytes'] for r in proof),'new_source_files_copied':0,'new_scratch_database_materialized':False,'existing_independent_storage_proof_reused_for_same_bytes':True,'old_storage_proof_witnesses':18330,'old_storage_proof_typed_tables':664,'wall_seconds':time.monotonic()-started,'numeric_teacher_oracles_executed':False,'resource_caps_added':False,'source_data_deleted':False,'full46_accepted':False}))
