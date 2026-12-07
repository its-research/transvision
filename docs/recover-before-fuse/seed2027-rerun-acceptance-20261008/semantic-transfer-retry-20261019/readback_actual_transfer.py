import json,hashlib,subprocess,shlex
from pathlib import Path
P=Path(__file__).resolve().parent
code=r'''
import json,hashlib,subprocess,sys,os,resource
os.sched_setaffinity(0,{0})
resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
r=Path('/home/lbin/rbf-forest2027-semantic-inputs-retry-20261019')
cid=(r/'supervision/owned-container-id').read_text().strip();d=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert not d['State']['Running'] and not d['State']['OOMKilled'] and d['State']['ExitCode']==0
q=json.loads((r/'qualification-contract.json').read_bytes());sys.path.insert(0,str(r));from receive_semantic_input_bundle_candidate import readback
raw=(r/'output/manifest.json').read_bytes();assert len(raw)==q['manifest_frame_bytes'] and hashlib.sha256(raw).hexdigest()==q['manifest_sha256']
proof=readback(r/'output/bundle',json.loads(raw),max_bytes=q['max_input_bytes'])
files={n:json.loads((r/n).read_bytes()) for n in ['output/terminal.json','supervision/input-admission.json','supervision/supervisor-terminal.json','shared-resource-admission.json','shared-resource-terminal.json']}
slot=Path('/home/lbin/rbf-shared-forest-teacher-storage-slot');assert not (slot/'active.json').exists()
release=[json.loads(f.read_bytes()) for f in slot.glob('released-*.json') if json.loads(f.read_bytes())['attempt']==str(r)];assert len(release)==1
pins=json.loads((r/'source-pins.json').read_bytes());assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in pins.items())
print(json.dumps(dict(proof=proof,files=files,slot_release=release[0],source_pins=pins,docker={k:d[k] for k in ['Id','State','HostConfig','Image']})))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=14400,check=True)
v=json.loads(r.stdout);launch=json.loads((P/'semantic-input-transfer-launch-20261019.json').read_bytes());assert v['source_pins']==launch['source_pins'];assert launch['returncode']==0 and 'sender_error' not in launch
assert v['files']['output/terminal.json']['status']=='completed';assert v['files']['supervision/input-admission.json']['guard_ready_before_request'];assert v['proof']['verified_files']==32692 and v['proof']['verified_bytes']==3096849673
h=v['docker']['HostConfig'];assert h['Memory']==h['MemorySwap']==2147483648 and h['CpusetCpus']=='0' and h['NanoCpus']==1000000000 and h['NetworkMode']=='none'
v.update(qualified=True,scientific_acceptance=False,scope='full actual semantic dependency byte readback; not scientific semantic acceptance')
with (P/'semantic-input-transfer-independent-readback-20261019.json').open('x') as f:json.dump(v,f,indent=2)
print(json.dumps({'qualified':True,'files':32692,'bytes':3096849673,'peak':v['files']['output/terminal.json']['memory_peak_bytes'],'scientific_acceptance':False}))
