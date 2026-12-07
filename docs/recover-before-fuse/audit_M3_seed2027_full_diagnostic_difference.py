from pathlib import Path
import json,hashlib,itertools,collections,datetime,math,gzip
P=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z');files=[P/'streams/mechanism'/s/'M3-seed-2027/diagnostics.jsonl.gz' for s in ['first','replay']];pins={}
for f in files:
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
 receipt=json.loads((f.parent/'receipt.json').read_bytes());assert h.hexdigest()==receipt['diagnostics_gzip_sha256'];pins[str(f)]=h.hexdigest()
counts=collections.Counter();maxima={};examples=[];frames=0;different=0;boxes=0
ignore={'diagnostic_commit_sha256','previous_diagnostic_commit_sha256','prediction_commit_sha256'}
def compare(a,b,path):
 if a==b:return
 if isinstance(a,dict) and isinstance(b,dict):
  assert set(a)==set(b),'schema differs'
  for k in a:
   if k not in ignore:compare(a[k],b[k],path+'/'+k)
 elif isinstance(a,list) and isinstance(b,list):
  if len(a)!=len(b):counts[path+'/length']+=1;return
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/*')
 elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool) and not isinstance(b,bool):
  assert math.isfinite(a) and math.isfinite(b);counts[path]+=1;maxima[path]=max(maxima.get(path,0),abs(a-b))
 else:counts[path+'/non_numeric']+=1
with gzip.open(files[0],'rt') as a,gzip.open(files[1],'rt') as b:
 for x,y in itertools.zip_longest(a,b):
  assert x is not None and y is not None;frames+=1;l=json.loads(x);r=json.loads(y);assert (l['sequence_id'],l['frame_id'])==(r['sequence_id'],r['frame_id']);boxes+=len(l['nodes'])
  before=sum(counts.values());compare(l,r,'')
  if sum(counts.values())>before:
   different+=1
   if len(examples)<8:examples.append({'sequence_id':l['sequence_id'],'frame_id':l['frame_id'],'different_leaf_values':sum(counts.values())-before})
assert frames==3316
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'input_full_SHA_verified':pins,'frames':frames,'first_nodes':boxes,'frames_with_non_commit_difference':different,'difference_counts':dict(counts),'maximum_absolute_numeric_errors':maxima,'first_different_frames':examples,'original_strict_failure_preserved':True,'full_original_history_CPU_dispatch_proven':False,'numeric_diagnosis_does_not_override_byte_parity':True,'full_E_acceptance':False}
f=Path('docs/recover-before-fuse/M3-seed2027-full-diagnostic-difference-current-20261011.json');f.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
