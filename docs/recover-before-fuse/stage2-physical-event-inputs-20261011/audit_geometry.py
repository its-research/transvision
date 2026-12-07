"""Independent exact-rational input audit; does not import tracking production."""
from pathlib import Path
from fractions import Fraction as F
import json, hashlib, datetime
R=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def q(x): return F(str(x))
def blocked(sensor,point,rect):
    low,high=F(0),F(1)
    for i in range(2):
        delta=point[i]-sensor[i]; a,b=map(q,rect[i])
        if not delta:
            if sensor[i]<a or sensor[i]>b:return False
        else:
            u,v=(a-sensor[i])/delta,(b-sensor[i])/delta
            low=max(low,min(u,v));high=min(high,max(u,v))
            if low>high:return False
    return high>0 and low<1
w=json.loads((R/'evaluator-world.json').read_text()); checks=[]
a,b=w['trajectories']['A'],w['trajectories']['B']
assert [q(a['origin'][i])+q(a['velocity'][i])*F(1) for i in range(2)] == [F(0),F(0)]
assert [q(b['origin'][i])+q(b['velocity'][i])*F(3,2) for i in range(2)] == [F(0),F(0)]
# Independently solve simultaneous squared separation over the entire interval.
o=[q(a['origin'][i])-q(b['origin'][i]) for i in range(2)]
v=[q(a['velocity'][i])-q(b['velocity'][i]) for i in range(2)]
tmin=-sum(o[i]*v[i] for i in range(2))/sum(x*x for x in v)
assert 0<=tmin<=2
minimum=sum((o[i]+v[i]*tmin)**2 for i in range(2));assert minimum>(2*q(w['collision_radius_per_object']))**2
for case in ('physical_path_crossing','geometric_occlusion_reappearance'):
    p=R/(case+'-input.json');d=json.loads(p.read_text());e=json.loads((R/(case+'-evaluator-only.json')).read_text())
    assert len(d['schedule'])==21 and [x['reference_us'] for x in d['schedule']]==w['time_us']
    ids={x['node_id']:x['evaluator_identity'] for x in e['truth']};obs=d['observations'];assert len(ids)==len(obs)
    expected=[]
    for stamp in w['time_us']:
        t=F(stamp,1000000)
        for identity,tr in w['trajectories'].items():
            pos=[q(tr['origin'][i])+q(tr['velocity'][i])*t for i in range(2)]
            for source,sensor in w['sensors'].items():
                vis=case=='physical_path_crossing' or not blocked(list(map(q,sensor)),pos,w['opaque_rectangle'])
                expected.append((stamp,identity,int(source),vis,pos))
    actual={(x['state_us'],ids[x['node_id']],x['source_id']):x for x in obs}
    assert len(actual)==len(obs)
    for stamp,identity,source,vis,pos in expected:
        key=(stamp,identity,source);assert (key in actual)==vis
        if vis:
            x=actual[key];assert list(map(q,x['mean'][:2]))==[q(float(y)) for y in pos]
            assert x['arrival_us']==stamp+10000 and x['information_us']==stamp
            assert 'evaluator_identity' not in x
    for event in d['schedule']:
        count=sum(x['arrival_us']<=event['decision_us'] for x in obs)
        assert count==event['available_observations']
        assert all(x['state_us']<=event['reference_us'] for x in obs[:count])
    checks.append({'case':case,'input_sha256':sha(p),'observations_independently_verified':len(obs),'all21_events_checked':True,'all_visibility_decisions_recomputed':len(expected)})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':sha(Path(__file__)),'world_sha256':sha(R/'evaluator-world.json'),'minimum_distance_squared_exact':str(minimum),'minimum_time_seconds_exact':str(tmin),'checks':checks,'exact_geometric_and_causal_input_checks_passed':True,'factor_or_tracking_acceptance':False,'real_sensor_occlusion_claim':False}
(R/'independent-geometry-input-admission.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
