import json,hashlib,sys,copy
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;ROOT=R.parents[2];sys.path.insert(0,str(ROOT))
from transvision.models.event_track_v2x.paper_nominal_admission import validate
sha=lambda b:hashlib.sha256(b).hexdigest()
def pin(p):return dict(path=str(p),sha256=sha(p.read_bytes()))
B=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
original=json.loads((R/'original-mapping-verification.json').read_bytes());candidates=json.loads((R/'schedule-candidates.json').read_bytes());positive=[];negative=[]
for s in original['results']:
 split=s['split'];root=B/f'{split}-seed1337/cache';mb=(root/'manifest.json').read_bytes();assert sha(mb)==s['cache_manifest_sha256'];m=json.loads(mb);index={}
 for e in m['frames']:
  b=(root/e['metadata']['path']).read_bytes();assert sha(b)==e['metadata']['sha256'];v=json.loads(b);index[v['sequence_id'],v['side'],v['frame_id']]=(json.dumps(e),b)
 cache=SimpleNamespace(manifest_json=mb,index=index,manifest_sha256=s['cache_manifest_sha256'])
 admission=dict(formal_config=pin(Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-formal-variant-config-recovery-20260929/v2v4real-nominal-10hz-formal-v1.json')),source_clock=pin(root.parent/'contract/clock.json'),mapping=pin(R/f'{split}-seed1337-clock-adapter.json'),projection=pin(Path(s['projection_path'])))
 path=R/f'{split}-seed1337-nominal-admission.json';path.write_text(json.dumps(admission,indent=2)+'\n');h=sha(path.read_bytes())
 for c in candidates['outputs']:
  if c['split']!=split:continue
  b=Path(c['path']).read_bytes();assert sha(b)==c['sha256'];events=[json.loads(x) for x in b.splitlines()];config={'nominal_schedule':dict(remote_delay_us=c['cav1_injected_delay_us'],deadline_us=100000,max_age_us=100000)}
  result=validate(cache,events,config,str(path),h);positive.append(dict(split=split,delay=c['cav1_injected_delay_us'],events=len(events),binding=result))
  mutations={'missing_event':events[:-1],'duplicate_event':events+[events[0]],'changed_deadline':copy.deepcopy(events)}
  mutations['changed_deadline'][0]['decision_us']+=1
  for name,bad in mutations.items():
   try:validate(cache,bad,config,str(path),h)
   except ValueError:negative.append(dict(split=split,delay=c['cav1_injected_delay_us'],case=name,rejected=True))
   else:raise AssertionError(name)
o=dict(positive=positive,negative=negative,metadata_only_test=True,actual_replay_executed=False,source_sha256={str(p):sha(p.read_bytes()) for p in [ROOT/'tools/event_track_v2x/run_paper.py',ROOT/'transvision/models/event_track_v2x/paper_nominal_clock.py',ROOT/'transvision/models/event_track_v2x/paper_nominal_admission.py']})
(R/'runtime-admission-check.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(dict(full_schedules_passed=len(positive),negative_cases_rejected=len(negative))))
