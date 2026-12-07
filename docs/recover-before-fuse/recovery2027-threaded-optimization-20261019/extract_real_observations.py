"""Frozen cache extraction for exact sequence0002, without tracker replay."""
import pathlib,sys,types,json,hashlib,dataclasses,time
ROOT=pathlib.Path('/runtime')
for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
 m=types.ModuleType(name);m.__path__=[str(ROOT/rel)];sys.modules[name]=m
from transvision.models.event_track_v2x.forest_cache_stream import VerifiedForestCache,CacheDelivery
from transvision.models.event_track_v2x.forest_tracking import cache_detections
cache=VerifiedForestCache(pathlib.Path('/inputs/artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed2027/cache-unpack/cache-v2'),'2c0616ca9c29f50a8936373aa42753c0f69add2d844198190af8d5e9b9a2b968')
events=json.loads(pathlib.Path('/job/real2027-inputs/sequence0002-events.json').read_text());expected=json.loads(pathlib.Path('/job/real2027-inputs/sequence0002-frozen-logits.json').read_text())
origin=min(json.loads(m)['box_reference_timestamp_us'] for key,(_,m) in cache.index.items() if key[0]=='0002')
seen={};n=0;start=time.monotonic();out=pathlib.Path('/output/raw-observations.jsonl');h=hashlib.sha256()
with out.open('xb') as stream:
 for index,event in enumerate(events):
  collected=[]
  for d in sorted((CacheDelivery(**v) for v in event['deliveries']),key=lambda d:(d.arrival_us,d.side,d.frame_id)):
   key=(d.side,d.frame_id)
   if key in seen:
    assert d.arrival_us>=seen[key][0] and d.frame_sha256==seen[key][1];continue
   seen[key]=(d.arrival_us,d.frame_sha256)
   collected.extend(cache_detections(cache.load_arrived(d,event['decision_us']),arrival_us=d.arrival_us,decision_us=event['decision_us'],origin_us=origin,minimum_raw_score=.05,maximum_detections=64,candidate_protocol='rbf-all-class-top64-v1'))
  assert len(collected)<=256
  for obs in collected:
   r=expected[n];assert r['row']==n and r['node_id']==obs.node.node_id and r['decision_us']==event['decision_us']
   assert obs.features[141]==(obs.state_us-origin)/1e8
   b=(json.dumps({'row':n,'event_index':index,'observation':dataclasses.asdict(obs)},sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();stream.write(b);h.update(b);n+=1
  if (index+1)%25==0:print(json.dumps({'stage':'raw_observation_binding','events':index+1,'rows':n,'elapsed_seconds':time.monotonic()-start,'ETA_seconds':None,'ETA_reason':'variable frame payloads'}),flush=True)
assert n==len(expected)
result={'passed':True,'events':len(events),'rows':n,'files_bytes':out.stat().st_size,'raw_observations_sha256':h.hexdigest(),'origin_us':origin,'context_indices_recomputed':False,'historical_restrictions_replayed':False,'real_event_parity_qualified':False,'elapsed_seconds':time.monotonic()-start}
pathlib.Path('/output/raw-binding-result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
