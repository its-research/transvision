"""Read sealed8-event reference metadata and exact payload sizes; no numeric oracle execution."""
from pathlib import Path
from collections import OrderedDict
import ast,datetime,hashlib,importlib.util,json,re,sqlite3,subprocess,time,zlib
P=Path(__file__).resolve().parent
DB=Path('/Volumes/Data/test/recover-before-fuse/teacher-hotpath-candidate-v2-20261022/readback/results/candidate/sequence-0.sqlite')
DB_SHA='673c6e7d287728d05a80fdcca9a19b9a1924dbff64f41442ec1b0c1b272f667f'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def simulate(requests,sizes):
 cache=OrderedDict();n=hits=misses=evictions=peak=0;digest=hashlib.sha256()
 for key in requests:
  digest.update(bytes.fromhex(key))
  if key in cache:cache.move_to_end(key);hits+=1;continue
  misses+=1;size=sizes[key]
  if size<=64*1024**2:
   cache[key]=size;n+=size
   while len(cache)>64 or n>64*1024**2:
    _,v=cache.popitem(last=False);n-=v;evictions+=1
   peak=max(peak,n)
 return dict(requests=len(requests),hits=hits,misses=misses,evictions=evictions,maximum_cached_payload_bytes=peak,request_order_sha256=digest.hexdigest(),reconstruction_calls_without_cache=len(requests),reconstruction_calls_with_policy=misses)
def main():
 start=time.monotonic();cpu=time.process_time();out=P/'full8-witness-reference-reuse-analysis.json';assert not out.exists()
 pressure=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);free=int(re.search(r'free percentage:\s*(\d+)%',pressure).group(1));assert free>=40
 prep=json.loads((P/'candidate-preparation.json').read_bytes());assert sha(DB)==DB_SHA and DB.stat().st_size==57012224
 for name,pin in [('compact_teacher_live_reader_frozen.py',prep['original_sha256']),('compact_teacher_live_reader_payload_cache_candidate.py',prep['candidate_sha256'])]:assert sha(P/name)==pin
 source=P/'control-inputs/source/independent-storage-v2';bound=[]
 for name in ['oracle.py','trajectory.py']:
  path=source/name;tree=ast.parse(path.read_bytes());bound.append({'path':str(path),'sha256':sha(path)})
  if name=='oracle.py':
   fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_candidate')
   calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='load_witness'];assert len(calls)==2
 # Read each exact legacy payload once to measure its actual cache byte charge.
 spec=importlib.util.spec_from_file_location('frozen_teacher_storage_reader',P/'compact_teacher_live_reader_frozen.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
 sizes={};raw_total=0
 with reader.connect(DB,DB_SHA) as db:
  keys=db.execute('SELECT sha,raw_bytes FROM main.priority_probe_witnesses ORDER BY sha').fetchall()
  for key,n in keys:
   row=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone();raw=zlib.decompress(row[1]);assert row[0]==n==len(raw) and hashlib.sha256(raw).hexdigest()==key;sizes[key]=len(row[1]);raw_total+=n
  numeric=[];trajectory=[];labels=events=initial_refs=0
  for ordinal,ab in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
   assert ordinal==events;events+=1;a=json.loads(ab)
   initial=a['initial_search_witnesses']['components']
   for component in a['components']:
    trajectory.append(initial[str(component['component'])]);initial_refs+=1
   for selection in a['allocation_trace']:
    for record in selection['allocation_training']['candidates']:
     w=record['probe_witness'];before,after=w['before_sha256'],w['after_sha256'];numeric.extend([before,after,before]);trajectory.extend([before,before,after,after]);labels+=1
 assert events==8 and labels==26049 and set(numeric)|set(trajectory)==set(sizes)
 result={'at':datetime.datetime.now().astimezone().isoformat(),'database':{'path':str(DB),'sha256':DB_SHA,'bytes':57012224},'events':events,'candidate_labels':labels,'unique_witnesses':len(sizes),'total_uncompressed_witness_bytes_once':raw_total,'total_legacy_compressed_payload_bytes_once':sum(sizes.values()),'largest_legacy_compressed_payload_bytes':max(sizes.values()),'numeric_reference_policy':simulate(numeric,sizes),'trajectory_reference_policy':simulate(trajectory,sizes),'trajectory_initial_witness_reads':initial_refs,'cache_policy':{'max_bytes':64*1024**2,'max_entries':64,'reset_between_numeric_and_trajectory_connections':True},'source_files':bound,'original_reader_sha256':prep['original_sha256'],'candidate_reader_sha256':prep['candidate_sha256'],'entry_sha256':sha(__file__),'memory_free_percent_before':free,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'storage_payload_SHA_checks_all_passed':True,'full_numeric_or_trajectory_execution':False,'cache_hit_counts_are_reference_order_policy_simulation':True,'full_sequence_or_teacher_qualified':False,'formal_or_end_to_end_speedup_claim':False,'active_tasks_modified':False,'failed_control_retried':False}
 assert sha(DB)==DB_SHA
 with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 assert json.loads(out.read_bytes())==result
 print(json.dumps({k:result[k] for k in ['events','candidate_labels','unique_witnesses','numeric_reference_policy','trajectory_reference_policy','wall_seconds','full_numeric_or_trajectory_execution']}))
if __name__=='__main__':main()
