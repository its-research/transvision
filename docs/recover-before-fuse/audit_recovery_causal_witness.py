import sys,json,hashlib,tempfile,pathlib
repo=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo))
sys.path.insert(0,str(repo/'tests/event_track_v2x'))
import argparse
p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
from test_persistent_beam_tracking import evidence_scene,tracker
from test_persistent_component_tracking import step,joint_action,PersistentComponentTracker,PersistentComponentConfig,ForestTrackingConfig
out=pathlib.Path(args.output)
raw,rows,new,newrows=evidence_scene()
with tempfile.TemporaryDirectory(dir='/private/tmp') as d:
 ts=[tracker(pathlib.Path(d)/'beam.db',1),PersistentComponentTracker(pathlib.Path(d)/'full.db',sequence_id='0003',config=PersistentComponentConfig(state=ForestTrackingConfig(active_limit=1,expansion_budget=3,max_model_regret=.05)))]
 first=[step(t,raw,rows) for t in ts]
 c=first[1].audit['components'][0];k=ts[1].kernels[c['component']]
 frontier=[k.parents(x['handle']) for x in c['frontier']];active=[k.parents(x['handle']) for x in c['active']]
 target=(-1,-1,1)
 covers=[p for p in frontier if target[:len(p)]==p]
 assert target not in active and len(covers)==1
 old_rows_before=[tuple(t._row(j) for j in range(3)) for t in ts]
 trace=[]
 result=[step(t,new,newrows,time=1200100,event='new') for t in ts]
 for i in range(13):
  assert result[0].audit['factor_rows_sha256']==result[1].audit['factor_rows_sha256']
  trace.append({'iteration':i,'beam_action':joint_action(ts[0],result[0]),'recoverable_action':joint_action(ts[1],result[1]),'audits':[r.audit for r in result]})
  if joint_action(ts[1],result[1])[2]==1:break
  result=[step(t,time=1300000+i,event='compute'+str(i)) for t in ts]
 assert joint_action(ts[0],result[0])[2]==0 and joint_action(ts[1],result[1])==(-1,-1,1,0,2)
 assert all(not x['audits'][1]['rescored_rows'] for x in trace)
 assert len({x['audits'][1]['factor_rows_sha256'] for x in trace})==1
 old_unchanged=[step(t,raw,rows).prediction_json==f.prediction_json for t,f in zip(ts,first)];assert all(old_unchanged)
 old_rows_after=[tuple(t._row(j) for j in range(3)) for t in ts]
 assert old_rows_before==old_rows_after
 for t in ts:t.close()
 sources=['tests/event_track_v2x/test_persistent_beam_tracking.py','tests/event_track_v2x/test_persistent_component_tracking.py','transvision/models/event_track_v2x/persistent_component_tracking.py','transvision/models/event_track_v2x/persistent_component_store.py']
 report={'auditor_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'old_rows_before':old_rows_before,'old_rows_after':old_rows_after,'old_rows_unchanged':old_rows_before==old_rows_after,'scope':'Synthetic causal witness only; not real-data or full F acceptance','initial_audits':[r.audit for r in first],'target_old_history':target,'initial_active':active,'initial_frontier':frontier,'independent_prefix_cover_count':len(covers),'covering_prefix':covers,'old_prediction_replay_unchanged':old_unchanged,'trace':trace,'source_sha256':{p:hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in sources}}
 with out.open('x') as f:json.dump(report,f,indent=2)
 print(json.dumps({'path':str(out),'cover_count':len(covers),'iterations':len(trace),'final_actions':[joint_action for joint_action in trace[-1]['recoverable_action']]}))
