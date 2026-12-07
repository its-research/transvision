"""Recompute frozen real candidate contexts; no tracker inference acceptance."""
import pathlib,sys,types,json,hashlib,time,bisect
ROOT=pathlib.Path('/runtime')
for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
 m=types.ModuleType(name);m.__path__=[str(ROOT/rel)];sys.modules[name]=m
from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
from transvision.models.event_track_v2x.identity_forest import IdentityNode
from transvision.models.event_track_v2x.forest_row_context import build_row_contexts
raw=pathlib.Path('/raw/raw-observations.jsonl');h=hashlib.sha256()
with raw.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
assert h.hexdigest()=='1caf3ae225e490dcfc4bc59bb60dcad0c30f37f17469cb711f1f894748d72300'
events=json.loads(pathlib.Path('/job/real2027-inputs/sequence0002-events.json').read_text());expected=json.loads(pathlib.Path('/job/real2027-inputs/sequence0002-frozen-logits.json').read_text());plan=json.loads(pathlib.Path('/job/real2027-plan.json').read_text());config=PaperForestTrackingConfig(**plan['configuration']['state'])
groups={};all_obs=[]
for line in raw.open():
 r=json.loads(line);v=r['observation'];v['node']=IdentityNode(**v['node']);obs=RawIdentityDetection(**v)
 assert r['row']==len(all_obs);groups.setdefault(r['event_index'],[]).append(obs);all_obs.append(obs)
committed=[];index_by_time=[];start=time.monotonic();checks=0
for ordinal,event in enumerate(events):
 new=groups.get(ordinal,[])
 def older(lo,hi):
  selected=index_by_time[bisect.bisect_left(index_by_time,(lo,-1)):bisect.bisect_right(index_by_time,(hi,len(all_obs))) ]
  for _,i in sorted(selected,key=lambda pair:pair[1]):yield i,committed[i]
 contexts=build_row_contexts(new,old_count=len(committed),older_candidates=older,config=config,decision_us=event['decision_us'],sequence_id='0002')
 for offset,c in enumerate(contexts):
  r=expected[len(committed)+offset];assert tuple(r['context_indices'])==c.indices;assert c.observations[-1].node.node_id==r['node_id'];checks+=1
 for obs in new:
  bisect.insort(index_by_time,(obs.state_us,len(committed)));committed.append(obs)
 if (ordinal+1)%25==0:print(json.dumps({'stage':'frozen_context_parity','events':ordinal+1,'rows':checks,'elapsed_seconds':time.monotonic()-start,'ETA_seconds':None,'ETA_reason':'variable historical neighborhoods'}),flush=True)
assert checks==21278
r={'passed':True,'events':452,'rows':checks,'context_indices_exact':True,'raw_sha256':h.hexdigest(),'elapsed_seconds':time.monotonic()-start,'history_replay_accepted':False}
pathlib.Path('/output/context-validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
