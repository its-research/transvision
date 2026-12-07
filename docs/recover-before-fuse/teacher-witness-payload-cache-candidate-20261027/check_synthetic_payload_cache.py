"""Synthetic immutable-storage parity/rejection controls only; no teacher numerics or real prefix input."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3,traceback,zlib
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def make(path,broken=None):
 db=sqlite3.connect(path);db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT,raw_bytes INTEGER,payload BLOB);CREATE TABLE priority_witness_chunks(sha TEXT,raw_bytes INTEGER,payload BLOB);');expected={}
 for i in range(4):
  obj={'kind':'synthetic','index':i,'rows':[[j,'frame'+str(j)] for j in range(12)]};raw=canonical(obj);key=hashlib.sha256(raw).hexdigest();expected[key]=raw
  if i%2:
   part=canonical(obj['rows']);h=hashlib.sha256(part).hexdigest();db.execute('INSERT INTO priority_witness_chunks VALUES(?,?,?)',(h,len(part),zlib.compress(part,1)));manifest={'format':'canonical_json_shared_list_chunks_v2','fields':{k:v for k,v in obj.items() if k!='rows'},'lists':{'rows':{'rows':12,'chunks':[h]}}};encoded=canonical(manifest);payload=b'RBFW2\x00'+len(encoded).to_bytes(4,'big')+zlib.compress(encoded,1)
  else:payload=zlib.compress(raw,1)
  db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',(key,len(raw),payload))
 if broken=='snapshot_sha':db.execute('UPDATE priority_probe_witnesses SET sha=? WHERE sha=?',('f'*64,next(iter(expected))))
 if broken=='chunk_sha':db.execute('UPDATE priority_witness_chunks SET payload=?',(zlib.compress(b'[]',1),))
 if broken=='missing_chunk':db.execute('DELETE FROM priority_witness_chunks')
 if broken=='raw_length':db.execute('UPDATE priority_probe_witnesses SET raw_bytes=raw_bytes+1')
 if broken=='trailing_compressed_data':db.execute('UPDATE priority_probe_witnesses SET payload=payload||?',(b'bad',))
 db.commit();db.close();return expected

def main():
 prep=json.loads((P/'candidate-preparation.json').read_bytes());old=Path(prep['original_source']);new=Path(prep['candidate_source']);assert sha(old)==prep['original_sha256'] and sha(new)==prep['candidate_sha256'];original=load('payload_cache_original',old);candidate=load('payload_cache_candidate',new);out=P/'synthetic-control-once';out.mkdir(exist_ok=False)
 try:
  good=out/'valid.sqlite';expected=make(good);digest=sha(good);calls={}
  for label,module in [('original',original),('candidate',candidate)]:
   raw_decode=module.decode;counter=[0]
   def counted(db,key,_decode=raw_decode,_counter=counter):_counter[0]+=1;return _decode(db,key)
   module.decode=counted;db=module.connect(good,digest)
   for key,raw in expected.items():
    first=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone();second=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone();assert first==second and first[0]==len(raw) and zlib.decompress(first[1])==raw and first[1]==zlib.compress(raw,1)
   calls[label]=counter[0]
   if label=='candidate':assert db._legacy_cache_bytes==sum(map(len,db._legacy_cache.values())) and len(db._legacy_cache)==4
   db.close()
   if label=='candidate':assert not db._legacy_cache and db._legacy_cache_bytes==0
   module.decode=raw_decode
  assert calls=={'original':8,'candidate':4}
  # Cache bounds affect reuse only; eviction and oversized entries remain byte exact.
  evictions={}
  for mode in ['entries','bytes']:
   raw_decode=candidate.decode;counter=[0]
   def counted(db,key,_decode=raw_decode,_counter=counter):_counter[0]+=1;return _decode(db,key)
   candidate.decode=counted;db=candidate.connect(good,digest)
   if mode=='entries':db._legacy_cache_max_entries=2
   else:db._legacy_cache_max_bytes=1
   keys=list(expected)
   for key in [keys[0],keys[1],keys[2],keys[0]]:
    payload=db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0];assert payload==zlib.compress(expected[key],1)
   assert counter[0]==4
   assert len(db._legacy_cache)<=db._legacy_cache_max_entries and db._legacy_cache_bytes<=db._legacy_cache_max_bytes;evictions[mode]=True;db.close();candidate.decode=raw_decode
  rejected=[]
  for kind in ['snapshot_sha','chunk_sha','missing_chunk','raw_length','trailing_compressed_data']:
   f=out/(kind+'.sqlite');mapping=make(f,kind);key='f'*64 if kind=='snapshot_sha' else list(mapping)[1] if kind in ['chunk_sha','missing_chunk'] else next(iter(mapping));outcomes=[]
   for module in [original,candidate]:
    db=module.connect(f,sha(f))
    try:db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
    except sqlite3.OperationalError:outcomes.append('rejected')
    else:outcomes.append('accepted')
    finally:db.close()
   assert outcomes==['rejected','rejected'],(kind,outcomes);rejected.append(kind)
  assert sha(good)==digest and sha(old)==prep['original_sha256'] and sha(new)==prep['candidate_sha256']
  result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'original_source_sha256':sha(old),'candidate_source_sha256':sha(new),'legacy_and_shared_chunk_witnesses':4,'compressed_legacy_bytes_exact':True,'repeated_decode_calls':calls,'entry_and_byte_cap_eviction_checks':evictions,'close_releases_cached_payloads':True,'malformed_controls_rejected_both':rejected,'synthetic_database_sha256':digest,'real_teacher_database_or_numeric_oracle_executed':False,'active_teacher_modified':False,'full_teacher_qualified':False,'formal_performance_claim':False}
  (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'scope':'synthetic software control','real_teacher_inputs_used':False},indent=2)+'\n');raise
if __name__=='__main__':main()
