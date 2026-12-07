"""Bounded immutable prefix storage-byte control; no target/trajectory/model execution."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,re,sqlite3,subprocess,time,traceback,zlib
P=Path(__file__).resolve().parent
DB=Path('/Volumes/Data/test/recover-before-fuse/teacher-hotpath-candidate-v2-20261022/readback/results/candidate/sequence-0.sqlite')
DB_SHA='673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'
MANIFEST=DB.parents[2]/'result-evidence-manifest.json'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 prep=json.loads((P/'candidate-preparation.json').read_bytes());old,new=Path(prep['original_source']),Path(prep['candidate_source']);assert sha(old)==prep['original_sha256'] and sha(new)==prep['candidate_sha256'];synthetic=P/'synthetic-control-once/result.json';r=json.loads(synthetic.read_bytes());assert r['compressed_legacy_bytes_exact'] and len(r['malformed_controls_rejected_both'])==5
 assert sha(MANIFEST)=='4da48702aa12c27b58f3b619ce5e9a25bdeca17b987b78d9804a503f362c60e7';assert DB.stat().st_size==57012224 and sha(DB)==DB_SHA
 mem=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);free=int(re.search(r'free percentage:\s*(\d+)%',mem).group(1))
 if free<40:print(json.dumps({'executed':False,'memory_admitted':False,'free_percentage':free}));return
 with sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
  candidates=db.execute('SELECT sha,raw_bytes FROM priority_probe_witnesses WHERE raw_bytes>0 AND raw_bytes<=? ORDER BY raw_bytes DESC,sha LIMIT 12',(4*1024**2,)).fetchall()
 assert candidates and len({k for k,n in candidates})==len(candidates)
 out=P/'sealed-prefix-byte-control-once';out.mkdir(exist_ok=False);binding={'at':datetime.datetime.now().astimezone().isoformat(),'input_database':str(DB),'database_SHA256':DB_SHA,'database_bytes':57012224,'prefix_evidence_manifest_SHA256':sha(MANIFEST),'original_reader_SHA256':sha(old),'candidate_reader_SHA256':sha(new),'software_control_SHA256':sha(synthetic),'entry_SHA256':sha(__file__),'selected_keys_and_raw_bytes':candidates,'maximum_raw_witness_bytes':4*1024**2,'memory_free_percent':free,'scope':'At most12 sealed real witnesses,3 consecutive reads each; storage byte parity only, not teacher numerical acceptance','no_target_or_model_execution':True}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
 try:
  baseline={};reports={}
  for label,path in [('original',old),('candidate',new)]:
   module=load('sealed_prefix_reader_'+label,path);decode=module.decode;calls=[0]
   def counted(db,key):calls[0]+=1;return decode(db,key)
   module.decode=counted;db=module.connect(DB,DB_SHA);start=time.monotonic();cpu=time.process_time();rows=[]
   try:
    for key,n in candidates:
     checks=[]
     for _ in range(3):
      row=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone();assert row is not None and row[0]==n;raw=zlib.decompress(row[1]);assert len(raw)==n and hashlib.sha256(raw).hexdigest()==key;pair=(row[0],row[1])
      if label=='original':
       if key not in baseline:baseline[key]=pair
       assert pair==baseline[key]
      else:assert pair==baseline[key]
      checks.append(hashlib.sha256(row[1]).hexdigest())
     assert len(set(checks))==1;rows.append({'witness_SHA256':key,'raw_bytes':n,'legacy_compressed_SHA256':checks[0],'three_reads_byte_exact':True})
    reports[label]={'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'decoded_witness_calls':calls[0],'rows':rows,'cached_compressed_bytes':getattr(db,'_legacy_cache_bytes',0)}
   finally:db.close()
  assert reports['original']['rows']==reports['candidate']['rows'];assert reports['original']['decoded_witness_calls']==3*len(candidates) and reports['candidate']['decoded_witness_calls']==len(candidates)
  assert sha(DB)==DB_SHA and sha(old)==binding['original_reader_SHA256'] and sha(new)==binding['candidate_reader_SHA256']
  result={'at':datetime.datetime.now().astimezone().isoformat(),'binding':binding,'reports':reports,'all_selected_real_prefix_legacy_compressed_and_decoded_bytes_exact':True,'physical_database_SHA_before_after_unchanged':True,'complete_teacher_numeric_or_trajectory_recomputed':False,'full46_teacher_qualified':False,'production_or_independent_task_changed':False,'original_tolerances_changed':False,'formal_timing_or_end_to_end_speedup_claim':False,'next':'Requires separate complete frozen numeric/trajectory/factor control and Linux/runtime/source binding before any future deployment; never substitute this storage-byte sample for complete target acceptance.'}
  (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'witnesses':len(candidates),'all_bytes_exact':True,'original_decode_calls':reports['original']['decoded_witness_calls'],'candidate_decode_calls':reports['candidate']['decoded_witness_calls'],'timing_scope':'bounded storage sample only','full_teacher_qualified':False}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'binding':binding,'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
