from pathlib import Path
import json,subprocess,uuid,hashlib
R=Path(__file__).resolve().parent
pre=json.loads((R.parent/'original-beam-CPU-runtime-preflight.json').read_bytes())
package={'files':[{'path':name,'sha256':h} for name,h in pre['source_pins'].items()]}
payload={'source_pins':{x['path']:x['sha256'] for x in package['files']},'cases':[],'run_id':uuid.uuid4().hex}
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 p=R/(case+'-input.json');f=R/(case+'-factors.json')
 payload['cases'].append({'case':case,'input':json.loads(p.read_bytes()),'factors':json.loads(f.read_bytes()),'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'factors_sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
script='PAYLOAD='+repr(payload)+'\n'+r'''
import os,sys,resource,json,hashlib,datetime,traceback,dataclasses,shutil
from pathlib import Path
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True;base=Path('/home/lbin/rbf-independent-native-20261011');src=Path('/home/lbin/rbf-independent-native-20261011/beam-cpu-source-8a6f708d165d44e78c4b99d1664486ac')
for name,h in PAYLOAD['source_pins'].items():assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h
sys.path[:0]=[str(src),str(base/'cpu312-torch241/site')]
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
from transvision.models.event_track_v2x.identity_forest import IdentityNode
from transvision.models.event_track_v2x.persistent_beam_tracking import PersistentBeamTracker,PersistentBeamConfig
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=2147483648 and shutil.disk_usage(base).free>=1073741824
out=base/('physical-event-beam-k4-'+PAYLOAD['run_id']);out.mkdir(exist_ok=False);reports=[]
config=PersistentBeamConfig(state=PaperForestTrackingConfig(active_limit=4,expansion_budget=256,action_budget=256,max_model_regret=.05))
(out/'execution-contract.json').write_text(json.dumps({'source_pins':PAYLOAD['source_pins'],'configuration':dataclasses.asdict(config),'CPU_affinity':[0],'RLIMIT_AS':2147483648,'CUDA_disabled':True,'synthetic_diagnostic_only':True},indent=2))
try:
 for item in PAYLOAD['cases']:
  folder=out/item['case'];folder.mkdir();d=item['input'];f=item['factors'];assert f['input_sha256']==item['input_sha256'];assert len(d['observations'])==len(f['rows'])
  (folder/'input.json').write_text(json.dumps(d,sort_keys=True,separators=(',',':')));(folder/'factors.json').write_text(json.dumps(f,sort_keys=True,separators=(',',':')))
  raw=[];sequence=item['case']
  for index,o in enumerate(d['observations']):
   features=np.zeros(203);features[138]=1.;features[200:202]=.8
   raw.append(RawIdentityDetection(sequence,IdentityNode(o['node_id'],o['source_id'],o['information_us'],o['arrival_us'],o['frame_id']),index,o['state_us'],o['mean'],o['covariance'],o['score'],features,'a'*64))
  rows=[tuple((j,float(v)) for j,v in x['choices']) for x in f['rows']];tracker=PersistentBeamTracker(folder/'tracker.sqlite',sequence_id=sequence,config=config);ingested=0
  with (folder/'event-log.jsonl').open('x') as log:
   for event in d['schedule']:
    begin={'case':sequence,'event_id':event['event_id'],'phase':'begin','time':datetime.datetime.now(datetime.timezone.utc).isoformat()};log.write(json.dumps(begin)+'\n');log.flush();print(json.dumps(begin),flush=True)
    n=event['available_observations'];commit=tracker.step(tuple(raw[ingested:n]),tuple(rows[ingested:n]),frame_id=event['event_id'],event_id=event['event_id'],reference_us=event['reference_us'],decision_us=event['decision_us'])
    (folder/(event['event_id']+'-prediction.json')).write_bytes(commit.prediction_json);(folder/(event['event_id']+'-audit.json')).write_bytes(commit.audit_json)
    end={'case':sequence,'event_id':event['event_id'],'phase':'end','completed_observations':n,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()};log.write(json.dumps(end)+'\n');log.flush();print(json.dumps(end),flush=True);ingested=n
  reports.append({'case':sequence,'events':len(d['schedule']),'observations':ingested,'database_sha256':tracker.close()})
 assert not torch.cuda.is_initialized()
 receipt={'completed':True,'reports':reports,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'independent_acceptance':False,'same_resource_claim':False,'output':str(out)}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
except BaseException as e:
 receipt={'completed':False,'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'reports':reports,'output':str(out),'automatic_retry':False}
 (out/'failure.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True);raise
'''
(R/'submission.json').write_text(json.dumps({'run_id':payload['run_id'],'source_pins':payload['source_pins'],'input_pins':[{k:x[k] for k in ['case','input_sha256','factors_sha256']} for x in payload['cases']],'runtime':'SSH112 CPU312 original irreversible beamK4','CPU_affinity':[0],'RLIMIT_AS':2147483648,'CUDA_disabled':True,'configuration':'original defaults with active_limit4 expansion256 action256 max_model_regret0.05','full21_events_per_case_required':True,'started':True},indent=2))
p=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
p.stdin.write(script);p.stdin.close()
with (R/('run-'+payload['run_id']+'.log')).open('x') as f:
 for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
code=p.wait();print('SSH_EXIT',code);raise SystemExit(code)
