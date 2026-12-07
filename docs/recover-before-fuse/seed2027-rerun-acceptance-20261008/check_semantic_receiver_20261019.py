from pathlib import Path
import sys,hashlib,json,random,time
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');sys.path.insert(0,str(p));import receive_input_bundle_candidate as old;import receive_semantic_input_bundle_candidate as new
rng=random.Random(1337);names=['a','a/b','a/b/c','x/y','x','../a','/a','a//b','a/./b','a\\b','.','']
def manifest(paths):return {'files':[dict(bundle_relative_path=n,bytes=1,sha256='0'*64) for n in paths],'total_bytes':len(paths)}
def outcome(fn,m):
 try:fn(m,1000);return 'accept'
 except ValueError:return 'reject'
count=0
for _ in range(1200):
 m=manifest(rng.choices(names,k=rng.randint(1,8)));assert outcome(old.entries,m)==outcome(new.entries,m);count+=1
for pair in [('a','a/b'),('a/b','a'),('a/b/c','a/b'),('a','a')]:
 assert outcome(new.entries,manifest(pair))=='reject';count+=1
m=manifest(['frames/s'+str(i//100)+'/f'+str(i) for i in range(32676)]);start=time.monotonic();assert len(new.entries(m,100000))==32676
result=dict(controls=count,large_manifest_files=32676,large_manifest_elapsed_seconds=time.monotonic()-start,old_receiver_sha256=hashlib.sha256((p/'receive_input_bundle_candidate.py').read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256((p/'receive_semantic_input_bundle_candidate.py').read_bytes()).hexdigest(),scope='path-validation equivalence only; original byte stream and fsync/readback unchanged',real_transfer=False)
with (p/'semantic-receiver-path-controls-20261019.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
