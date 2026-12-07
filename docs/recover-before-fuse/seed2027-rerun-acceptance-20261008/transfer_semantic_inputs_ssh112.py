"""Guarded serialized semantic input transfer; default preparation only."""
import base64,hashlib,json,os,shlex,subprocess,sys,time
from pathlib import Path
from transfer_forest2027_inputs_ssh112 import write_all
HERE=Path(__file__).resolve().parent
HELPERS=HERE.parent/'teacher-compact-storage-20261014'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
def sha(b):return hashlib.sha256(b).hexdigest()
DEPLOY=r'''
import os,sys,json,base64,hashlib,subprocess,resource
from pathlib import Path
header=bytearray()
while True:
 b=os.read(0,1)
 if not b:raise ValueError('missing setup frame')
 header.extend(b)
 if len(header)>1048576:raise ValueError('setup frame too large')
 if b==b'\n':break
p=json.loads(header);r=Path(p['root'])
assert str(r) in ('/home/lbin/rbf-semantic-input-entry-controls-20261019','/home/lbin/rbf-forest2027-semantic-inputs-20261019')
assert not r.exists() and not any(x.is_symlink() for x in (r,*r.parents))
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert not Path('/home/lbin/rbf-shared-forest-teacher-storage-slot/active.json').exists()
r.mkdir();(r/'output').mkdir()
for n,spec in p['files'].items():
 assert '/' not in n and n not in ('.','..')
 raw=base64.b64decode(spec['data'],validate=True);assert hashlib.sha256(raw).hexdigest()==spec['sha256']
 with (r/n).open('xb') as f:f.write(raw)
os.execv(sys.executable,[sys.executable,'-u',str(r/'harness.py')])
'''
def prepare(qualification):
 assert not (HELPERS/'eta-storage-exact-retry-authorization-20261019.json').exists()
 q=json.loads((HERE/'semantic-input-transfer-contract-20261019.json').read_bytes())
 for n,h in q['source_pins'].items():assert sha((HERE/n).read_bytes())==h
 if qualification:
  payload=b'abc'+b'z'*(2*1024**2)
  manifest={'files':[{'bundle_relative_path':'one','bytes':3,'sha256':sha(b'abc')},{'bundle_relative_path':'dir/two','bytes':len(payload)-3,'sha256':sha(payload[3:])}],'total_bytes':len(payload)}
  raw=json.dumps(manifest).encode();raw+=b' '*(q['manifest_frame_bytes']-len(raw))
  q.update(manifest_sha256=sha(raw),expected_files=2,expected_bytes=len(payload),max_input_bytes=len(payload))
  q['resource_contract']['wall_seconds']=240
  remote='/home/lbin/rbf-semantic-input-entry-controls-20261019'
 else:
  raw=(HERE/'semantic-input-bundle-manifest-20261019.json').read_bytes();manifest=json.loads(raw);payload=None
  assert sha(raw)==q['manifest_sha256'] and len(raw)==q['manifest_frame_bytes']
  proof=json.loads((HERE/'semantic-input-entry-independent-readback-20261019.json').read_bytes())
  assert proof['qualified'] and proof['scientific_acceptance'] is False
  remote='/home/lbin/rbf-forest2027-semantic-inputs-20261019'
 # Existing frozen stream transport cap must reject before SSH or container creation.
 if q['expected_bytes'] + q['manifest_frame_bytes'] > 128*1024**2:
  raise ValueError('combined payload exceeds frozen 128MiB stream cap; no deployment permitted')
 q['image']=IMAGE
 mapping={'job.py':'semantic_input_receiver_job_candidate.py','harness.py':'semantic_input_transfer_harness_candidate.py'}
 for n in ['receive_semantic_input_bundle_candidate.py','receive_pinned_manifest_frame_candidate.py','shared_input_storage_supervisor_candidate.py','shared_storage_lease_candidate.py','guard_first_input_supervisor_candidate.py','guarded_input_stream_candidate.py']:mapping[n]=n
 files={n:(HERE/local).read_bytes() for n,local in mapping.items()}
 files['exact_container_wall_guard.py']=(HELPERS/'exact_container_wall_guard.py').read_bytes()
 if not qualification:
  for n,b in files.items():assert sha(b)==proof['source_pins'][n],n
 files['qualification-contract.json']=json.dumps(q).encode()
 pins={n:sha(b) for n,b in files.items()};files['source-pins.json']=json.dumps(pins).encode()
 header=json.dumps({'root':remote,'files':{n:{'data':base64.b64encode(b).decode(),'sha256':sha(b)} for n,b in files.items()}}).encode()+b'\n'
 assert len(header)<=1048576
 return q,manifest,raw,payload,remote,pins,header

def main():
 args=sys.argv[1:];assert args in ([],['--qualify'],['--execute'])
 qualification=args!=['--execute'];q,m,raw,payload,remote,pins,header=prepare(qualification)
 if not args:print(json.dumps({'setup_bytes':len(header),'manifest_bytes':len(raw),'network_accessed':False}));return
 name='semantic-input-entry-launch-20261019.json' if qualification else 'semantic-input-transfer-launch-20261019.json'
 receipt=HERE/name;assert not receipt.exists()
 with receipt.open('x') as f:json.dump({'status':'dispatching','root':remote,'source_pins':pins,'scientific_acceptance':False},f,indent=2)
 proc=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 record={'root':remote,'source_pins':pins,'manifest_sha256':q['manifest_sha256'],'expected_bytes':q['expected_bytes'],'expected_files':q['expected_files'],'scientific_acceptance':False}
 try:
  fd=proc.stdin.fileno();os.set_blocking(fd,False);deadline=time.monotonic()+q['resource_contract']['wall_seconds']
  write_all(fd,header,deadline);write_all(fd,raw,deadline)
  if qualification:write_all(fd,payload,deadline)
  else:
   sent_bytes=0;started=time.monotonic()
   for number,entry in enumerate(m['files'],1):
    h=hashlib.sha256();count=0
    with Path(entry['original_path']).open('rb') as f:
     for block in iter(lambda:f.read(1024**2),b''):
      count+=len(block);h.update(block);write_all(fd,block,deadline)
    assert count==entry['bytes'] and h.hexdigest()==entry['sha256']
    sent_bytes+=count
    if number%1000==0 or number==len(m['files']):
     elapsed=time.monotonic()-started;rate=sent_bytes/elapsed
     progress={'stage':'SSH payload delivery, not receiver acceptance','files_sent':number,'files_total':len(m['files']),'bytes_sent':sent_bytes,'bytes_total':q['expected_bytes'],'observed_unix':time.time(),'delivery_ETA_seconds':(q['expected_bytes']-sent_bytes)/rate,'ETA_scope':'sender delivery only; fsync and independent readback ETA unknown'}
     print(json.dumps(progress),flush=True)
     with (HERE/'semantic-input-transfer-sender-progress-20261019.jsonl').open('a') as log:log.write(json.dumps(progress)+'\n');log.flush();os.fsync(log.fileno())
 except BaseException as exc:record.update(sender_error=repr(exc))
 finally:proc.stdin.close();proc.stdin=None
 out,err=proc.communicate(timeout=q['resource_contract']['wall_seconds']+60)
 record.update(returncode=proc.returncode,stdout=out.decode(),stderr=err.decode())
 receipt.write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps({k:v for k,v in record.items() if k!='source_pins'}))
 if proc.returncode or 'sender_error' in record:raise SystemExit(1)
if __name__=='__main__':main()
