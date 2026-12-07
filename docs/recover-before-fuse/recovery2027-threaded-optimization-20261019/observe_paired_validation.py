"""Read-only observation of the exact live attempt; never starts or stops jobs."""
import json,pathlib,shlex,subprocess
remote=r'''
import pathlib,json,subprocess,sys,time,datetime,hashlib
r=pathlib.Path('/home/lbin/rbf-recovery2027-paired-replay-v2-20261019')
info=json.loads(subprocess.check_output(['docker','inspect','f126bb5216fff80be2c90980f6ec9bddf190493306a6fdf66789c1dfdb09a3e1'],text=True,timeout=15))[0]
assert info['Name']=='/rbf-recovery2027-paired-replay-v2-20261019'
pins=json.loads((r/'source-pins.json').read_text())
for n in ['durable_eta_log_candidate.py','conditional_eta_extension_candidate.py']:
 assert hashlib.sha256((r/n).read_bytes()).hexdigest()==pins[n]
sys.path.insert(0,str(r))
from durable_eta_log_candidate import read_verified
from conditional_eta_extension_candidate import assess
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'container_id':info['Id'],'state':info['State'],'scientific_acceptance':False}
try:
 rows,head=read_verified(r/'output/eta.jsonl',attempt_id=r.name,max_bytes=67108864)
 out['eta_head']=head;out['latest_eta']=rows[-1];out['eta_assessment']=assess(rows,now=time.time(),max_log_age_seconds=180,allow_unknown_eta=True)
 actual=[x for x in rows if x.get('actual_event_state',{}).get('stage') in ('event_begin','event_end','paired_event_verified') and 'heartbeat' not in x.get('actual_event_state',{}).get('observation','').lower()]
 out['latest_actual_transitions']=[{'observed_at':x['observed_at'],'event':x['actual_event_state']} for x in actual[-6:]]
 out['seconds_since_actual_transition']=max(0,time.time()-actual[-1]['observed_at']) if actual else None
 out['progress_boundary']='A returned single arm is actual progress, not a verified pair or terminal acceptance'
except (ValueError,OSError) as e:out['eta_readback_error']=str(e)
f=r/'output/paired-events.jsonl'
if f.exists():
 data=f.read_bytes();lines=data.split(b'\n')[:-1];pairs=[json.loads(x) for x in lines if x]
 out['paired_events']=len(pairs);out['expected_events']=452
 out['search_steps']=sum(x['action_search_steps'] for x in pairs)
 out['nonzero_search_events']=sum(x['action_search_steps']>0 for x in pairs)
 out['last_pair']=pairs[-1] if pairs else None
 out['prefix_timing_seconds']={k:sum(x[k] for x in pairs) for k in ['baseline_seconds','threaded_seconds']}
 out['prefix_timing_scope']='single CPU correctness run, not full replay speedup or four-core qualification'
pid=info['State']['Pid']
if pid:
 status=pathlib.Path(f'/proc/{pid}/status')
 try:out['process_status']=[x for x in status.read_text().splitlines() if x.startswith(('State:','Threads:','VmRSS:','VmHWM:','Cpus_allowed_list:'))]
 except OSError as e:out['process_observation_error']=str(e)
for name in ['failure.json','paired-replay-result.json']:
 f=r/'output'/name
 if f.exists():out[name]=json.loads(f.read_text())
print(json.dumps(out))
'''
x=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=40)
if x.returncode:raise RuntimeError(x.stderr)
out=json.loads(x.stdout);p=pathlib.Path(__file__).resolve().parent
(p/'paired-live-observation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
