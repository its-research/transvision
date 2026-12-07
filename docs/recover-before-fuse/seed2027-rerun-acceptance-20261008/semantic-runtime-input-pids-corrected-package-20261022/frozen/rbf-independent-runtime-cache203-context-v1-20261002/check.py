"""Verifier software gate over a sealed failed prefix, without production rerun."""
import copy
import json
import math
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np

from cache203 import (CacheAdmission, canonical, close, digest, expected_context,
                      physical_rows, sha, verify_database, xyz_euler, ROOT)

D = Path(__file__).parent
O = ROOT/'artifacts/rbf-independent-runtime-cache203-context-software-v1-20261002/final-gate'
DB = ROOT/'artifacts/rbf-independent-identity-forest-preflight-v1-20261001/preserved-v2-rbf-seed1337-0000.sqlite'
DB_SHA = '43cc89e706c692ccbe278a7e396a4dbdbcc1cd3784a11e6630e61be2ad6b7495'
CK = ROOT/'artifacts/spd-nested-identity-seed1337-2027-byte-freeze-20260930/seed1337/checkpoint.json'


def rewrite_raw(db, key):
    raw = json.loads(db.execute('SELECT raw FROM observations WHERE i=0').fetchone()[0])
    if key == 'wrong_frozen_appearance': raw['features'][10] += .1
    elif key == 'wrong_covariance_axis_transform': raw['covariance'][0][0] += .1
    elif key == 'wrong_calibrated_score':
        raw['score'] -= .1;db.execute('UPDATE observations SET score=? WHERE i=0',(raw['score'],))
    elif key == 'car_filter_class_relabel': raw['features'][138:141] = [0,1,0]
    elif key == 'wrong_first_arrival_clock':
        raw['node']['arrival_us'] += 1;db.execute('UPDATE observations SET arrival_us=? WHERE i=0',(raw['node']['arrival_us'],))
    else: raise AssertionError('unknown raw mutation')
    db.execute('UPDATE observations SET raw=?,sha=? WHERE i=0',(canonical(raw),digest(raw)))


def unit_checks():
    angles = [(.2,-.3,.4),(1.5,.4,2.9),(-2.8,-.5,.2),(.1,.3,-2.9)]
    for x,y,z in angles:
        rx=np.array([[1,0,0],[0,math.cos(x),-math.sin(x)],[0,math.sin(x),math.cos(x)]])
        ry=np.array([[math.cos(y),0,math.sin(y)],[0,1,0],[-math.sin(y),0,math.cos(y)]])
        rz=np.array([[math.cos(z),-math.sin(z),0],[math.sin(z),math.cos(z),0],[0,0,1]])
        close(xyz_euler(rz@ry@rx),[x,y,z],'independent pose inverse')
    m=dict(sequence_id='fixture',frame_id='fixture',side='vehicle-side',box_reference_timestamp_us=2000000,
           source_image_timestamp_us=2100000,lidar_to_world_row_rotation=np.eye(3).tolist(),lidar_to_world_translation=[100,200,20])
    a=dict(states=np.tile([0,0,0,2,4,3,0,1,2],(3,1)),covariances=np.tile(np.eye(9),(3,1,1)),
           appearance=np.eye(3,128),raw_scores=np.array([.05,.8,.8]),scores=np.array([.1,.7,.6]),
           class_indices=np.array([0,1,2]),appearance_valid=np.ones(3,dtype=bool))
    rows=physical_rows(m,a,[1,2,0],2200000,1000000,'a'*64)
    assert [r['detection_index'] for r in rows] == [1,2,0]
    assert [int(np.argmax(r['features'][138:141])) for r in rows] == [1,2,0]
    for r in rows:
        close(r['mean'],[100,200,20,4,2,3,-math.pi/2,1,2],'legacy world conversion')
        close(r['covariance'],np.eye(9),'identity covariance')
        close(r['features'][141:145],[.01,.1,.1,0],'causal timing channels')
        assert r['features'].shape == (203,)
    assert physical_rows(m,a,[],2200000,1000000,'a'*64) == []
    config=dict(max_parent_gap_us=2000000,gate_distance_m=8.,parent_limit=2)
    current=dict(state_us=2000000,mean=np.zeros(9),node=dict(source_id=0,frame_id='c',arrival_us=3000000))
    previous=[]
    # Same-frame exclusion; two exact spatial ties; inclusive time/distance
    # gates; a third tied candidate loses by global raw index.
    for i,(clock,xy,frame,source) in enumerate([(0,8,'a',1),(2000000,8,'b',1),(2000000,8,'d',1),(0,0,'c',0),(4000001,0,'e',1),(2000000,8.01,'f',1)]):
        r=copy.deepcopy(current);r['state_us']=clock;r['mean'][0]=xy;r['node'].update(frame_id=frame,source_id=source);previous.append(r)
    assert expected_context(previous,current,config,3000000) == [0,1,6]
    future=copy.deepcopy(previous);future[0]['node']['arrival_us']=3000001
    try:expected_context(future,current,config,3000000)
    except AssertionError:pass
    else:raise AssertionError('future history admitted')
    return dict(analytic_pose_inverses=4,all_class_synthetic_rows=3,empty_candidate_frame=True,
                exact_tie_time_distance_and_future_history_checks=True,production_invoked=False)


def main():
    assert not O.exists();O.mkdir(parents=True);started=time.monotonic()
    sources={p.name:sha(p) for p in D.glob('*.py')};mutations=[]
    try:
        units=unit_checks();admission=CacheAdmission(1337,CK)
        result=verify_database(DB,DB_SHA,admission,allow_prefix=True,
                               progress=lambda p:print(json.dumps(p),flush=True))
        assert result['events']==72 and result['rows']==2959 and result['complete_original_sequence'] is False
        kinds=('wrong_frozen_appearance','wrong_covariance_axis_transform','wrong_calibrated_score',
               'car_filter_class_relabel','wrong_first_arrival_clock','wrong_checkpoint_binding',
               'missing_causal_parent','fabricated_reference_clock','missing_competed_observation')
        for key in kinds:
            target=O/(key+'.sqlite');shutil.copyfile(DB,target);db=sqlite3.connect(target)
            if key in kinds[:5]:rewrite_raw(db,key)
            elif key=='wrong_checkpoint_binding':db.execute('UPDATE meta SET v=? WHERE k=?',(canonical('f'*64),'scorer_binding'))
            elif key=='missing_causal_parent':
                ordinal,blob=db.execute('SELECT ordinal,audit FROM events WHERE ordinal=1').fetchone();audit=json.loads(blob)
                index=next(i for i,v in enumerate(audit['cache_ingestion']['scorer_context_indices']) if len(v)>1)
                audit['cache_ingestion']['scorer_context_indices'][index].pop(0)
                db.execute('UPDATE events SET audit=? WHERE ordinal=?',(canonical(audit),ordinal))
            elif key=='fabricated_reference_clock':
                value=json.loads(db.execute('SELECT prediction FROM events WHERE ordinal=0').fetchone()[0]);value['box_reference_timestamp_us']+=1
                db.execute('UPDATE events SET prediction=? WHERE ordinal=0',(canonical(value),))
            elif key=='missing_competed_observation':db.execute('DELETE FROM observations WHERE i=0')
            db.commit();db.close()
            try:verify_database(target,sha(target),admission,allow_prefix=True)
            except AssertionError as e:mutations.append(dict(kind=key,database_sha256=sha(target),rejected=True,reason=str(e)))
            else:raise AssertionError('corrupted runtime/cache contract admitted: '+key)
        try:verify_database(DB,DB_SHA,admission,allow_prefix=False)
        except AssertionError as e:assert str(e)=='incomplete original schedule'
        else:raise AssertionError('partial historical prefix admitted as complete')
        assert sha(DB)==DB_SHA and sources=={p.name:sha(p) for p in D.glob('*.py')}
        report=dict(kind='rbf_independent_runtime_cache203_context_verifier_software_gate_v1',sources=sources,
                    fixture=result,unit_checks=units,rejection_mutations=mutations,full_schedule_requirement_rejects_historical_prefix=True,
                    historical_failed_forest_acceptance_changed=False,real_exclusive_cohort_admitted=False,
                    complete_online_method_accepted=False,full_Stage2_complete=False,paper_performance_complete=False,
                    frozen_tolerances_unchanged=True,atol=1e-8,rtol=1e-8,production_rerun=False,
                    elapsed_seconds=time.monotonic()-started)
        (O/'software-gate.json').write_bytes(canonical(report)+b'\n');print(json.dumps(report),flush=True)
    except BaseException as e:
        (O/'failure.json').write_bytes(canonical(dict(type=type(e).__name__,message=str(e),sources=sources,
            completed_mutations=len(mutations),production_rerun=False,real_cohort_admitted=False))+b'\n');raise


if __name__=='__main__':main()
