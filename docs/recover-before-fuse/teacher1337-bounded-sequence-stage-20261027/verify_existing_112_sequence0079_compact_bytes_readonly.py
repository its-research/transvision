from pathlib import Path,PurePosixPath
import datetime,gzip,hashlib,json,time
B=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected')
M=B/'compact-storage.json';assert hashlib.sha256(M.read_bytes()).hexdigest()=='a05d1358be07f4b2bb384fec599b452319a82b36454d328f68aef1f65cb7428a'
manifest=json.loads(M.read_bytes());assert manifest['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
expected={'rank-6/0079/audit.jsonl': {'bytes': 549287505, 'sha256': 'af2c731470a89e78ad2266591b31d59f4a37a14fb91061403d802696dbc449b9'}, 'rank-6/0079/plan.json': {'bytes': 18645, 'sha256': '8754fbe8eaaf150f8ea18caf446ca631472decc5bb0a95b4b7514c48c356fae7'}, 'rank-6/0079/predictions.jsonl': {'bytes': 7413646, 'sha256': '9339e7299c660a956db70799db5a2a59de738019bb0c265439a1feaaa11d67d5'}, 'rank-6/0079/receipt.json': {'bytes': 842, 'sha256': '231d00ed41a15e6966c33d561b7ab9037734e8fcc196babdb0ddc7075b53d753'}, 'rank-6/0079/resources.json': {'bytes': 36146, 'sha256': '0e8c942b5a13d78121d189c4416c8d5479ca8c2c3b4f92829ab775aac2f8e9c8'}, 'rank-6/0079/sequence-0.sqlite': {'bytes': 3798466560, 'sha256': 'd5898053c055498b96fd051c9185b1980006af527e8bfafddcc1c2ebab3d6a91'}, 'rank-6/0079/timings.json': {'bytes': 4094, 'sha256': '17fc9c93b6cabdd33c5c569664556675a20327e444f360c3483211500895f4ed'}}
rows=[r for r in manifest['files'] if r['original_name'].startswith('rank-6/0079/')]
assert len(rows)==7 and {r['original_name'] for r in rows}==set(expected)
started=time.monotonic();proof=[]
for r in rows:
 assert (r['original_bytes'],r['original_sha256'])==(expected[r['original_name']]['bytes'],expected[r['original_name']]['sha256'])
 rel=PurePosixPath(r['stored_name']);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[:2]==('rank-6','0079')
 p=B/rel;assert p.is_file() and not any(t.is_symlink() for t in [p,*p.parents]);before=p.stat();assert before.st_size==r['stored_bytes']
 h=hashlib.sha256();stored=0
 with p.open('rb') as src:
  for block in iter(lambda:src.read(1024**2),b''):h.update(block);stored+=len(block)
 if r['encoding']=='shared_witness_sqlite_v2+gzip':
  assert h.hexdigest()==r['stored_sha256']=='a27b3e047a40467127f2ae81f551ad4b669629c9bb325ebe9a81e1d3a18408c4'
  sr=B/r['storage_receipt'];assert hashlib.sha256(sr.read_bytes()).hexdigest()=='45d37034f21ea28f333d679e1250cd71d126be12415a2be8cc845af2fc8eb44e'
  storage=json.loads(sr.read_bytes());assert storage['source_sha256']==r['original_sha256'] and storage['source_bytes']==r['original_bytes']
  assert storage['output_sha256']==r['decoded_sha256']=='e23655f0f6eae77b232fe9cce737d9a46644a00e4c08496cc87984aa460eede9'
  assert storage['output_bytes']==r['decoded_bytes']==798720000 and storage['witnesses']==15751
  assert len(storage['tables'])==469 and storage['all_witness_raw_bytes_equal'] is True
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
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0079','rank':6,'task_id':'da292c8e4a084b689f8b1daedbc42cbd','current_seven_stored_members_and_decoded_SHA_passed':True,'members':proof,'stored_member_bytes_total':sum(r['stored_bytes'] for r in proof),'source_raw_payload_bytes':sum(r['source_bytes'] for r in proof),'new_source_files_copied':0,'new_scratch_database_materialized':False,'existing_independent_storage_proof_reused_for_same_bytes':True,'old_storage_proof_witnesses':15751,'old_storage_proof_typed_tables':469,'wall_seconds':time.monotonic()-started,'numeric_teacher_oracles_executed':False,'resource_caps_added':False,'source_data_deleted':False,'full46_accepted':False}))
