import json
from pathlib import Path
from paired_progress import summarize_pair
original={'timestamp':10,'data':{'variant':'original','event_count':8,'wall_seconds':263}}
finished={'timestamp':9,'data':{'stage':'paper_replay_events','total':8,'completed':8}}
started={'timestamp':20,'data':{'stage':'paper_replay_events','total':8,'completed':0}}
advanced={'timestamp':22,'data':{'stage':'paper_replay_events','total':8,'completed':4}}
checks=[]
r=summarize_pair([advanced,started,finished,original]);assert r['active_variant']=='candidate' and r['latest_active_progress']['data']['completed']==4;checks.append('original8_not_candidate8')
r=summarize_pair([started,original,finished]);assert r['latest_active_progress']['data']['completed']==0;checks.append('counter_reset_retained')
r=summarize_pair([finished,original]);assert r['active_variant'] is None and r['latest_active_progress'] is None;checks.append('no_unobserved_candidate_claim')
r=summarize_pair([advanced]);assert r['active_variant'] is None;checks.append('truncated_window_no_guess')
r=summarize_pair([original,{'timestamp':30,'data':{'variant':'candidate','event_count':8,'wall_seconds':8}}]);assert not r['paired_acceptance_verified'];checks.append('measurements_not_acceptance')
r=summarize_pair([{'timestamp':40,'data':{'phase':'combined_storage_admission_passed_start_full46'}}]);assert not r['full46_teacher_accepted'];checks.append('producer_marker_not_full_acceptance')
(Path(__file__).parent/'paired-progress-controls.json').write_text(json.dumps({'checks':checks,'count':len(checks),'synthetic_metadata_only':True},indent=2)+'\n');print(json.dumps(checks))
