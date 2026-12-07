"""Storage-only full witness comparison. Never invokes teacher numerical oracles."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3,sys,time,zlib,traceback
HERE=Path(__file__).resolve().parent
STORE=Path('/metadata')
DB=STORE/'sequence0032.compact.sqlite'
DB_SHA='e5722dc74b3b2d8d95efa5bd911d620245ffa1883c9f33ac81aef4d893c95aad'
READERS={'original':'56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10',
 'candidate':'99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def write(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')

def main():
 out=Path('/output/full0032-storage-byte-comparison');out.mkdir(exist_ok=False)
 readers={};started=time.monotonic();cpu_started=time.process_time();failure=None
 try:
  for name,pin in READERS.items():
   path=HERE/(name+'_reader.py');assert sha(path)==pin
   spec=importlib.util.spec_from_file_location(name+'_independent_transport_control',path)
   mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);readers[name]=mod
  # Generated fixtures establish cache isolation and original rejection behavior first.
  fixtures=[]
  for i in range(2):
   f=out/('generated-'+str(i)+'.sqlite');db=sqlite3.connect(f)
   db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB);CREATE TABLE priority_witness_chunks(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB);')
   raw=b'{"generated_storage_only":[1,2,3]}'
   key=hashlib.sha256(raw).hexdigest()
   db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',(key,len(raw),zlib.compress(raw) if i==0 else zlib.compress(b'wrong')))
   db.commit();db.close();fixtures.append(f)
  for name,mod in readers.items():
   original_decode=mod.decode;decode_calls=[0]
   def counted_decode(db,key,original_decode=original_decode,decode_calls=decode_calls):
    decode_calls[0]+=1
    return original_decode(db,key)
   mod.decode=counted_decode
   db=mod.connect(fixtures[0],sha(fixtures[0]));a=db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0]
   b=db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0]
   assert a==b==zlib.compress(raw,1)
   assert decode_calls[0]==(1 if name=='candidate' else 2)
   if name=='candidate':assert db.payload_cache_stats()['hits']==1
   db.close()
   if name=='candidate':assert db.payload_cache_stats()['stored_bytes']==0
   broken=mod.connect(fixtures[1],sha(fixtures[1]));rejected=False
   try:broken.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
   except sqlite3.OperationalError:rejected=True
   finally:broken.close()
   assert rejected,'per-connection isolation and original corruption rejection required'
   mod.decode=original_decode
  write(out/'generated-controls.json',dict(exact_legacy_bytes=True,cache_hit_avoids_cold_decode=True,
   corrupt_payload_rejected_by_both=True,cache_does_not_cross_database=True,cache_released_on_close=True,
   numerical_oracles_executed=False))
  assert sha(DB)==DB_SHA
  storage=json.loads((STORE/'sequence0032-original-storage.json').read_bytes())
  independent=json.loads((STORE/'rank6-independent-storage.json').read_bytes())
  assert storage['output_sha256']==DB_SHA
  assert independent['status']=='completed' and independent['all_witnesses_independently_decoded']
  assert independent['archive_sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
  original=next(r for r in independent['databases'] if r['member']=='rank-6/0032/sequence-0.sqlite')
  assert original['storage_receipt_sha256']==sha(STORE/'sequence0032-original-storage.json')
  assert storage['witnesses']==original['witnesses']==21861 and original['tables']==559
  old=readers['original'].connect(DB,DB_SHA);new=readers['candidate'].connect(DB,DB_SHA)
  total=0;legacy_bytes=0;raw_bytes=0;digest=hashlib.sha256();last_keys=[]
  try:
   sql='SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha'
   for a,b in zip(old.execute(sql),new.execute(sql),strict=True):
    assert a==b,'legacy SQLite view bytes differ'
    key,size,payload=a;raw=zlib.decompress(payload)
    assert len(raw)==size and hashlib.sha256(raw).hexdigest()==key
    total+=1;legacy_bytes+=len(payload);raw_bytes+=size
    digest.update(key.encode());digest.update(len(payload).to_bytes(8,'big'));digest.update(payload)
    last_keys.append(key)
    if len(last_keys)>32:last_keys.pop(0)
    if total%500==0:print(json.dumps(dict(phase='full0032_transport_bytes_compared',witnesses=total,required=21861,wall_seconds=time.monotonic()-started)),flush=True)
   assert total==21861
   sweep_stats=new.payload_cache_stats();sweep_wall=time.monotonic()-started
   # Same32 real keys, same256 SQL calls, original and candidate outputs must remain byte-identical.
   hot={};timings={}
   for name,db in [('original',old),('candidate',new)]:
    t=time.monotonic();cpu=time.process_time();h=hashlib.sha256()
    for repeat in range(8):
     for key in last_keys:
      payload=db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0]
      h.update(payload)
    hot[name]=h.hexdigest();timings[name]=dict(wall_seconds=time.monotonic()-t,CPU_seconds=time.process_time()-cpu,SQL_calls=256)
   assert hot['original']==hot['candidate']
   final_stats=new.payload_cache_stats()
   assert final_stats['hits']>sweep_stats['hits']
  finally:old.close();new.close()
  assert sha(DB)==DB_SHA and all(sha(HERE/(k+'_reader.py'))==v for k,v in READERS.items())
  assert new.payload_cache_stats()['stored_bytes']==0
  result=dict(at=datetime.datetime.now().astimezone().isoformat(),scope='complete original0032 witness transport bytes only',
   original_reader_SHA=READERS['original'],candidate_reader_SHA=READERS['candidate'],physical_compact_SHA=DB_SHA,
   source_raw_SQLite_SHA=storage['source_sha256'],all_witnesses_compared=total,legacy_payload_bytes=legacy_bytes,
   decoded_raw_witness_bytes=raw_bytes,ordered_legacy_payload_digest=digest.hexdigest(),all_legacy_SQL_bytes_equal=True,
   all_raw_witness_SHA_passed=True,first_full_sweep_wall_seconds=sweep_wall,sweep_cache_stats=sweep_stats,
   hot_window_timings=timings,hot_window_output_digest=hot['original'],final_cache_stats=final_stats,
   cache_released_on_close=True,teacher_targets_recomputed=False,teacher_numeric_acceptance=False,
   end_to_end_teacher_speedup_proven=False,formal_resource_comparison=False,A100_modified=False,existing0060_modified=False)
  write(out/'result.json',result);print(json.dumps(result),flush=True)
 except BaseException:
  failure=traceback.format_exc();write(out/'failure.json',dict(traceback=failure,automatic_retry=False));raise
 finally:
  write(out/'terminal.json',dict(failure=failure,wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu_started,
   source_deleted=False,automatic_retry=False,numerical_oracles_executed=False))

if __name__=='__main__':main()
