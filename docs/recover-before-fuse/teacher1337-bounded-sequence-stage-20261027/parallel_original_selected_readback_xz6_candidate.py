"""Lossless four-SSH range readback; no source writes, HTTP restart or numerical work."""
from pathlib import Path
import concurrent.futures,hashlib,json,shlex,shutil,subprocess,time,importlib.util
_reader_path=Path(__file__).with_name("strict_single_xz_range_reader.py")
assert hashlib.sha256(_reader_path.read_bytes()).hexdigest()=='98b680e116d7aa76ecb08d514584bff12a478e7c3145f3c1720b11ee04ca586e'
_reader_spec=importlib.util.spec_from_file_location("strict_single_xz_range_reader",_reader_path)
_reader_module=importlib.util.module_from_spec(_reader_spec);_reader_spec.loader.exec_module(_reader_module)
StrictSingleXZReader=_reader_module.StrictSingleXZReader
NAMES={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'}
REMOTE=r'''
from pathlib import Path
import hashlib,json,re,sys,lzma
p=json.load(sys.stdin);root=Path(p['root']);assert root.parent.parent==Path('/home/lbin')
match=re.fullmatch(r'rbf-teacher1337-rank([0-7])-sequence([0-9]{4})-source-stream-20[0-9]{6}T[0-9]{4}',root.parent.name);assert match and root.name=='selected'+match.group(2)
assert root.is_dir() and not any(x.is_symlink() for x in (root,*root.parents))
compressor=lzma.LZMACompressor(format=lzma.FORMAT_XZ,check=lzma.CHECK_CRC64,preset=6);encoded_hash=hashlib.sha256();encoded_count=0
allowed={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'};rows=[];identities={}
for row in p['ranges']:
 name=row['name'];start=row['offset'];count=row['bytes'];total=row['source_bytes'];assert name in allowed and all(type(x) is int for x in (start,count,total)) and start>=0 and count>=0 and start+count<=total
 source=root/name;before=source.stat();identity=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns];assert source.is_file() and not source.is_symlink() and before.st_size==total
 h=hashlib.sha256();remaining=count
 with source.open('rb') as f:
  f.seek(start)
  while remaining:
   data=f.read(min(1024**2,remaining));assert data;encoded=compressor.compress(data);sys.stdout.buffer.write(encoded);encoded_hash.update(encoded);encoded_count+=len(encoded);h.update(data);remaining-=len(data)
 after=source.stat();assert identity(before)==identity(after)
 if name in identities:assert identities[name]==identity(after)
 identities[name]=identity(after);rows.append({'name':name,'offset':start,'bytes':count,'sha256':h.hexdigest()})
encoded=compressor.flush();sys.stdout.buffer.write(encoded);encoded_hash.update(encoded);encoded_count+=len(encoded)
sys.stdout.buffer.flush();print(json.dumps({'compressed_transport':{'encoded_bytes':encoded_count,'encoded_sha256':encoded_hash.hexdigest(),'decoded_bytes':sum(r['bytes'] for r in rows)},'ranges':rows,'source_identities':identities,'source_modified':False,'numeric_execution':False}),file=sys.stderr,flush=True)
'''
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def partitions(expected,lanes=4):
 assert type(lanes) is int and 1<=lanes<=4 and set(expected)==NAMES
 result=[[] for _ in range(lanes)]
 for name in sorted(expected):
  n=expected[name]['bytes'];assert type(n) is int and n>=0
  if n<4*1024**2:result[0].append({'name':name,'offset':0,'bytes':n,'source_bytes':n});continue
  ends=[(n*k//lanes//4096)*4096 for k in range(lanes)]+[n]
  for k in range(lanes):
   assert ends[k+1]>=ends[k];result[k].append({'name':name,'offset':ends[k],'bytes':ends[k+1]-ends[k],'source_bytes':n})
 return result
def consume(stream,ranges,directory,lane):
 rows=[]
 for k,row in enumerate(ranges):
  target=directory/(str(lane)+'-'+str(k)+'.part');left=row['bytes'];h=hashlib.sha256()
  with target.open('xb') as f:
   while left:
    b=stream.read(min(1024**2,left));assert b,'truncated range stream';left-=len(b);h.update(b);f.write(b)
  rows.append({'name':row['name'],'offset':row['offset'],'bytes':row['bytes'],'sha256':h.hexdigest(),'path':str(target)})
 assert not stream.read(1),'extra bytes in range stream'
 return rows
def check_remote(rows,remote):
 assert len(rows)==len(remote['ranges']) and remote['source_modified'] is False and remote['numeric_execution'] is False
 for local,pin in zip(rows,remote['ranges']):
  for key in ('name','offset','bytes','sha256'):assert local[key]==pin[key],key
  f=Path(local['path']);assert f.stat().st_size==local['bytes'] and digest(f)==local['sha256']
def assemble(expected,rows,destination):
 assert len(rows)==len({(r['name'],r['offset'],r['bytes']) for r in rows}),'duplicate range'
 destination.mkdir();result=[]
 for name,pin in sorted(expected.items()):
  parts=sorted([r for r in rows if r['name']==name],key=lambda r:r['offset']);assert parts,name
  count=0;h=hashlib.sha256();f=destination/name
  with f.open('xb') as out:
   for row in parts:
    assert row['offset']==count,'overlapping/missing range';part=Path(row['path']);assert part.stat().st_size==row['bytes'] and digest(part)==row['sha256']
    with part.open('rb') as src:
     for b in iter(lambda:src.read(1024**2),b''):out.write(b);h.update(b);count+=len(b)
  assert count==pin['bytes'] and h.hexdigest()==pin['sha256'] and digest(f)==pin['sha256'],name
  result.append({'path':str(f),'bytes':count,'sha256':pin['sha256']})
 assert {r['name'] for r in rows}==set(expected)
 return result
def transfer(root,expected,destination,controls):
 assert set(expected)==NAMES and not destination.exists();controls.mkdir();fragments=controls/'fragments';fragments.mkdir()
 assert shutil.disk_usage(controls).free>2*sum(p['bytes'] for p in expected.values())+120*1024**3
 groups=partitions(expected);start=time.monotonic()
 def worker(lane,ranges):
  errors=controls/('lane-'+str(lane)+'.jsonl')
  with errors.open('xb') as log:
   child=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
   child.stdin.write(json.dumps({'root':str(root),'ranges':ranges}).encode());child.stdin.close()
   try:
    decoded=StrictSingleXZReader(child.stdout,sum(row['bytes'] for row in ranges));rows=consume(decoded,ranges,fragments,lane);encoding_proof=decoded.complete_encoding_proof()
   finally:child.stdout.close()
   code=child.wait()
  assert code==0,'source range transfer failed; retain all parts, no retry'
  lines=[json.loads(line) for line in errors.read_text().splitlines() if line.startswith('{')];assert len(lines)==1;check_remote(rows,lines[0]);assert all(encoding_proof[k]==lines[0]['compressed_transport'][k] for k in ('encoded_bytes','encoded_sha256','decoded_bytes'));return {'lane':lane,'encoding_proof':encoding_proof,'SSH_observed_exit_code':code,'ranges':rows,'source_identities':lines[0]['source_identities']}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(worker,k,g) for k,g in enumerate(groups) if g];results=[f.result() for f in futures]
 identities={}
 for result in results:
  for name,identity in result['source_identities'].items():
   if name in identities:assert identities[name]==identity
   identities[name]=identity
 rows=[r for result in results for r in result['ranges']];copied=assemble(expected,rows,destination)
 report={'transport_codec':'single_XZ_CRC64_preset6','encoding_proofs':[r['encoding_proof'] for r in results],'four_lane_SSH_exit_codes':[r['SSH_observed_exit_code'] for r in results],'lanes':len(results),'complete_members_full_original_SHA_reread':copied,'source_identities':identities,'wall_seconds':time.monotonic()-start,'fragments_retained':True,'all_sources_preserved':True,'numeric_execution':False,'formal_same_resource_I':False}
 with (controls/'transfer-result.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 return report
