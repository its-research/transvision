import os,json,hashlib
from pathlib import Path
from tools.event_track_v2x import evaluate_v2v4real_native_vehicle as w
root=Path('/Users/lbin/transvision/docs/recover-before-fuse/K-v2v-native-cluster-bootstrap-20261012/native-engine-pilot-v2');source=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference');native=w.load_native(source);work=root/'draw';os.chdir(work/'AB3DMOT');e=native.trackingEvaluation(t_sha='rbf_vehicle',mail=native.mailpy.Mail(''),cls='car',eval_3diou=True,eval_2diou=False,num_hypo=1,thres=.25,evaluate_v2v4real=True,seq_eval_mode='all',v2v4real_split='val');assert e.loadTracker() and e.loadGroundtruth();e.compute3rdPartyMetrics();idx=[8,0,8,3,2,0,1,8,4];slots=[]
for slot,original in enumerate(idx):
 actual=e.gt_trajectories[slot];expected=[-1,-1] if original==0 else [1,1]
 assert list(actual)==[1] and actual[1]==expected,(slot,actual,expected)
 assert e.n_frames[slot]==w.SEQUENCES[f'{original:04d}']
 slots.append({'slot':slot,'original':original,'gt_track_id':1,'tracker_history':actual[1],'frames':e.n_frames[slot]})
assert (e.tp,e.fn,e.fp,e.id_switches,e.fragments)==(14,4,4,0,0)
r={'scope':'independent inspection of exact native engine per-slot trajectory state on the duplicate-sequence synthetic draw','slots':slots,'global_counts':{'TP':e.tp,'FN':e.fn,'FP':e.fp,'IDS':e.id_switches,'Frag':e.fragments},'all_expected_per_slot_histories_verified':True,'identity_id_1_reused_across_all_slots_without_cross_slot_history':True,'source':w.source_evidence(source),'formal_bootstrap_executed':False,'full_K_acceptance':False};(root/'independent-per-slot-identity-trace.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
