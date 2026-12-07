"""Exact seed2027 input transfer. Default checks locally; --execute sends once."""
import base64,hashlib,json,os,select,shlex,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
HELPERS=HERE.parent.parent/'teacher-compact-storage-20261014'
sys.path.insert(0,str(HELPERS))
from launch_phase_window_sqlite_profile_ssh112 import HARNESS
MANIFEST=HERE/'original-input-bundle-manifest-20261019.json'
CONTRACT=HERE/'original-input-transfer-contract-20261019.json'
REMOTE='/home/lbin/rbf-forest2027-original-inputs-20261019'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()

DEPLOY=r'''
import os,sys,json,base64,hashlib,subprocess,shutil
from pathlib import Path
# Do not buffer any payload bytes while reading the setup frame.
header=bytearray()
while True:
 b=os.read(0,1)
 if not b:raise ValueError('missing setup frame')
 header.extend(b)
 if len(header)>1048576:raise ValueError('setup frame too large')
 if b==b'\n':break
p=json.loads(header);r=Path(p['root']);assert str(r)=='/home/lbin/rbf-forest2027-original-inputs-20261019'
assert not r.exists() and not any(x.is_symlink() for x in (r,*r.parents))
assert 1 in os.sched_getaffinity(0)
# Preserve 8GiB floor +16GiB teacher outputs +6GiB other +2GiB numeric,
# as well as this input bundle, even while the teacher retry is pending.
reserve=32*1024**3+p['max_input_bytes']
free=shutil.disk_usage(r.parent).free;assert free>reserve
mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>8*1024**3
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
 cpus=d['HostConfig']['CpusetCpus'];assert cpus
 occupied=set()
 for s in cpus.split(','):
  ends=list(map(int,s.split('-')));occupied.update(range(ends[0],ends[-1]+1))
 assert 1 not in occupied,'existing CPU1 container must be preserved'
r.mkdir()
for name,spec in p['files'].items():
 assert '/' not in name and name not in ('.','..')
 raw=base64.b64decode(spec['data'],validate=True);assert hashlib.sha256(raw).hexdigest()==spec['sha256']
 with (r/name).open('xb') as f:f.write(raw)
(r/'admission.json').write_text(json.dumps({'free_bytes':free,'reserved_free_bytes':reserve,'MemAvailable_bytes':int(mem['MemAvailable'].split()[0])*1024,'CPU':1,'scientific_acceptance':False}))
print(json.dumps({'setup_ready':True,'manifest_sha256':p['manifest_sha256']}),flush=True)
os.execv(sys.executable,[sys.executable,'-u',str(r/'harness.py')])
'''

def prepare():
 contract=json.loads(CONTRACT.read_bytes());manifest=json.loads(MANIFEST.read_bytes())
 assert sha(MANIFEST)==contract['manifest_sha256']
 assert len(manifest['files'])==contract['expected_files']==10
 assert sum(x['bytes'] for x in manifest['files'])==contract['expected_bytes']==94866519
 assert contract['max_input_bytes']==134217728
 assert contract['resource_contract']['CPU_affinity']==[1]
 assert contract['resource_contract']['wall_seconds']==600
 proof=json.loads((HERE/'input-receiver-linux-verified-20261019.json').read_bytes())
 mapping={'input_receiver_job_candidate.py':'job.py','receive_input_bundle_candidate.py':'receive_input_bundle_candidate.py','guard_first_input_supervisor_candidate.py':'guard_first_input_supervisor_candidate.py','guarded_input_stream_candidate.py':'guarded_input_stream_candidate.py'}
 files={}
 for local,remote in mapping.items():
  raw=(HERE/local).read_bytes();assert hashlib.sha256(raw).hexdigest()==proof['source_pins']['valid/'+remote];files[remote]=raw
 guard=(HELPERS/'exact_container_wall_guard.py').read_bytes();assert hashlib.sha256(guard).hexdigest()==proof['source_pins']['valid/exact_container_wall_guard.py'];files['exact_container_wall_guard.py']=guard
 for spec in manifest['files']:
  f=Path(spec['original_path']);assert f.stat().st_size==spec['bytes'] and sha(f)==spec['sha256']
 harness=HARNESS.replace('from guard_first_container_supervisor_candidate import supervise','from guard_first_input_supervisor_candidate import supervise').replace('import os,json,hashlib','import os,json,hashlib,sys')
 harness=harness.replace(" '--mount','type=bind,src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly',\n",'')
 harness=harness.replace("'CPU':2","'CPU':1").replace("'--cpuset-cpus','2'","'--cpuset-cpus','1'").replace("'wall_seconds':240","'wall_seconds':600")
 harness=harness.replace("request={'source_pins':pins}","request={'manifest_sha256':hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest(),'payload_bytes':94866519}")
 harness=harness.replace("expected_guard_sha256=pins['exact_container_wall_guard.py'])","expected_guard_sha256=pins['exact_container_wall_guard.py'],payload_source_fd=0,payload_bytes=94866519)")
 files.update({'harness.py':harness.encode(),'manifest.json':MANIFEST.read_bytes(),'qualification-contract.json':CONTRACT.read_bytes()})
 pins={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
 files['source-pins.json']=json.dumps(pins).encode()
 compile(harness,'harness','exec');compile(DEPLOY,'deploy','exec')
 payload={'root':REMOTE,'max_input_bytes':contract['max_input_bytes'],'manifest_sha256':sha(MANIFEST),'files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
 return manifest,payload,pins

def write_all(fd,raw,deadline):
 view=memoryview(raw)
 while view:
  left=deadline-time.monotonic()
  if left<=0 or not select.select([],[fd],[],left)[1]:raise TimeoutError('SSH payload delivery deadline')
  try:n=os.write(fd,view)
  except BlockingIOError:continue
  view=view[n:]

def main():
 manifest,payload,pins=prepare()
 if sys.argv[1:]!=['--execute']:
  assert not sys.argv[1:];print(json.dumps({'offline_checks_passed':True,'files':10,'bytes':94866519,'network_accessed':False}));return
 receipt=HERE/'forest2027-input-transfer-launch-20261019.json';assert not receipt.exists()
 process=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 record={'source_pins':pins,'manifest_sha256':sha(MANIFEST),'launcher_sha256':sha(Path(__file__)),'scientific_acceptance':False}
 try:
  fd=process.stdin.fileno();os.set_blocking(fd,False);deadline=time.monotonic()+600
  write_all(fd,json.dumps(payload).encode()+b'\n',deadline)
  if not select.select([process.stdout],[],[],30)[0]:raise TimeoutError('SSH setup readiness timeout')
  ready=json.loads(process.stdout.readline());assert ready=={'setup_ready':True,'manifest_sha256':sha(MANIFEST)}
  for spec in manifest['files']:
   with Path(spec['original_path']).open('rb') as src:
    for block in iter(lambda:src.read(1048576),b''):write_all(fd,block,deadline)
 except BaseException as exc:record.update(sender_error_type=type(exc).__name__,sender_error=str(exc))
 finally:
  process.stdin.close();process.stdin=None
 stdout,stderr=process.communicate(timeout=650)
 record.update(returncode=process.returncode,stdout=stdout.decode(),stderr=stderr.decode(),remote_root=REMOTE)
 with receipt.open('x') as f:json.dump(record,f,indent=2)
 print(json.dumps(record));raise SystemExit(1 if process.returncode or 'sender_error' in record else 0)
if __name__=='__main__':main()
