"""Isolated original-byte CPU beam dependency preflight; no experiment run."""
from pathlib import Path
import json,hashlib,base64,uuid,subprocess
r=Path(__file__).resolve().parent;package=json.loads((r.parent/'v2v-full-replay-inputs-20261011/import-probe-package.json').read_bytes());name='transvision/models/event_track_v2x/persistent_beam_tracking.py';data=Path(name).read_bytes();payload={'pins':{x['path']:x['sha256'] for x in package['files']},'beam_name':name,'beam_sha256':hashlib.sha256(data).hexdigest(),'beam':base64.b64encode(data).decode(),'id':uuid.uuid4().hex}
script='PAYLOAD='+repr(payload)+'\n'+r'''
import os,sys,resource,hashlib,json,base64,dataclasses
from pathlib import Path
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True;base=Path('/home/lbin/rbf-independent-native-20261011');old=base/'import-probe-dbaf7325';new=base/('beam-cpu-source-'+PAYLOAD['id']);new.mkdir(exist_ok=False)
for name,h in PAYLOAD['pins'].items():
 data=(old/name).read_bytes();assert hashlib.sha256(data).hexdigest()==h
 target=new/name;target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb') as stream:stream.write(data)
beam=base64.b64decode(PAYLOAD['beam']);assert hashlib.sha256(beam).hexdigest()==PAYLOAD['beam_sha256']
with (new/PAYLOAD['beam_name']).open('xb') as stream:stream.write(beam)
sys.path[:0]=[str(new),str(base/'cpu312-torch241/site')]
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from transvision.models.event_track_v2x.persistent_beam_tracking import PersistentBeamTracker,PersistentBeamConfig
from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
config=PersistentBeamConfig(state=PaperForestTrackingConfig(active_limit=4));assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
for name,h in PAYLOAD['pins'].items():assert hashlib.sha256((new/name).read_bytes()).hexdigest()==h
assert hashlib.sha256((new/PAYLOAD['beam_name']).read_bytes()).hexdigest()==PAYLOAD['beam_sha256']
print(json.dumps({'source_root':str(new),'all_original_source_pins_rechecked':True,'beam_sha256':PAYLOAD['beam_sha256'],'configuration':dataclasses.asdict(config),'CPU_affinity':sorted(os.sched_getaffinity(0)),'RLIMIT_AS':2147483648,'CUDA_disabled':True,'scientific_replay_started':False,'same_resource_claim':False}))
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=script,text=True,capture_output=True)
if p.returncode:print(p.stderr);raise SystemExit(p.returncode)
d=json.loads(p.stdout);d['source_pins']=payload['pins'];d['source_pins'][name]=payload['beam_sha256'];d['launcher_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(r/'original-beam-CPU-runtime-preflight.json').write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='source_pins'},indent=2))
