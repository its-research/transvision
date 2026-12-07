"""Bounded transport-only comparison; existing transfers and numerical jobs untouched."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,shlex,subprocess,time
P=Path(__file__).resolve().parent
OUT=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-source-transfer-four-lane-control-20261028T0309')
SIZE=2364956672;BLOCK=8*1024**2
RANGES=[{'offset':((SIZE*k//4)//4096)*4096,'bytes':BLOCK} for k in range(4)]
REMOTE=r'''
from pathlib import Path
import hashlib,json,os,sys,time
p=json.load(sys.stdin);f=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225/selected0084/sequence-0.sqlite');before=f.stat()
assert before.st_size==2364956672 and f.is_file() and not any(x.is_symlink() for x in (f,*f.parents))
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>8*1024**3
assert 1<=len(p['ranges'])<=4 and sum(r['bytes'] for r in p['ranges'])<=32*1024**2
rows=[]
with f.open('rb') as src:
 for r in p['ranges']:
  offset=r['offset'];length=r['bytes'];assert type(offset) is type(length) is int and offset>=0 and length==8*1024**2 and offset+length<=before.st_size
  src.seek(offset);h=hashlib.sha256();left=length
  while left:
   b=src.read(min(1024**2,left));assert b;h.update(b);sys.stdout.buffer.write(b);left-=len(b)
  rows.append({'offset':offset,'bytes':length,'sha256':h.hexdigest()})
sys.stdout.buffer.flush();after=f.stat();identity=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns];assert identity(before)==identity(after)
print(json.dumps({'ranges':rows,'source_identity_before_after':identity(after),'MemAvailable':mem['MemAvailable'],'resource_caps_added':False,'source_modified':False,'numeric_execution':False}),file=sys.stderr,flush=True)
'''
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def copy_ranges(label,ranges):
 binary=OUT/(label+'.bin');err=OUT/(label+'.controls.jsonl');start=time.monotonic()
 with binary.open('xb') as dest,err.open('xb') as errors:
  child=subprocess.Popen(['ssh','-C','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=subprocess.PIPE,stdout=dest,stderr=errors)
  child.stdin.write(json.dumps({'ranges':ranges}).encode());child.stdin.close();code=child.wait()
 duration=time.monotonic()-start
 assert code==0,label+' read-only control failed; preserve, no retry'
 controls=[json.loads(line) for line in err.read_text().splitlines()];assert len(controls)==1;remote=controls[0];assert len(remote['ranges'])==len(ranges)
 assert binary.stat().st_size==sum(r['bytes'] for r in ranges)
 with binary.open('rb') as f:
  for expected,pin in zip(ranges,remote['ranges']):assert pin['offset']==expected['offset'] and pin['bytes']==expected['bytes'] and hashlib.sha256(f.read(expected['bytes'])).hexdigest()==pin['sha256']
 return {'label':label,'binary':str(binary),'bytes':binary.stat().st_size,'SHA':sha(binary),'wall_seconds':duration,'remote':remote}
def phase(label,parallel):
 print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'phase':label,'lanes':4 if parallel else 1,'bytes':4*BLOCK,'numeric_execution':False}),flush=True);start=time.monotonic()
 if parallel:
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   futures=[pool.submit(copy_ranges,label+'-'+str(k),[row]) for k,row in enumerate(RANGES)];rows=[f.result() for f in futures]
  h=hashlib.sha256()
  for row in rows:h.update(Path(row['binary']).read_bytes())
  combined=h.hexdigest()
 else:
  rows=[copy_ranges(label,RANGES)];combined=rows[0]['SHA']
 result={'label':label,'lanes':4 if parallel else 1,'bytes':4*BLOCK,'wall_seconds':time.monotonic()-start,'combined_plaintext_SHA':combined,'streams':rows};save(OUT/(label+'.json'),result);print(json.dumps({k:v for k,v in result.items() if k!='streams'}),flush=True);return result
def main():
 assert not OUT.exists();OUT.mkdir();claim=P/'source-transfer-four-lane-control-once.json';save(claim,{'at':datetime.datetime.now().astimezone().isoformat(),'output':str(OUT),'entry_SHA':sha(__file__),'source':str(RANGES),'existing_plain_and_compressed_readbacks_preserved':True,'new_HTTP_source_attempt':False,'numeric_execution':False,'automatic_retry':False})
 results=[]
 try:
  for label,parallel in [('round1-single',False),('round1-four',True),('round2-four',True),('round2-single',False)]:results.append(phase(label,parallel))
  assert len({r['combined_plaintext_SHA'] for r in results})==1
  identities={tuple(s['remote']['source_identity_before_after']) for r in results for s in r['streams']};assert len(identities)==1
  one=sum(r['wall_seconds'] for r in results if r['lanes']==1)/2;four=sum(r['wall_seconds'] for r in results if r['lanes']==4)/2
  final={'at':datetime.datetime.now().astimezone().isoformat(),'results':results,'all_plaintext_bytes_equal_SHA':True,'single_mean_seconds':one,'four_mean_seconds':four,'single_over_four_ratio':one/four,'under_existing_concurrent_load':True,'full_file_throughput_not_proven':True,'formal_same_resource_I':False,'existing_transfers_untouched':True,'numeric_execution':False,'source_deleted':False};save(OUT/'terminal-comparison.json',final);print(json.dumps({k:v for k,v in final.items() if k!='results'}),flush=True)
 except BaseException as e:
  save(OUT/'failure-preserved.json',{'at':datetime.datetime.now().astimezone().isoformat(),'error_type':type(e).__name__,'completed_phases':len(results),'automatic_retry':False,'numeric_execution':False});raise
if __name__=='__main__':main()
