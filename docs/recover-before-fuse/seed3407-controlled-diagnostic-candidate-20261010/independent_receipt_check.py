"""Inspect a downloaded diagnostic receipt; no experiment execution or acceptance."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parent
r=json.loads(a.receipt.read_text());plan=json.loads((root/'plan.json').read_text());submission=json.loads((root/'submission.json').read_text())
checks={'task_binding':r.get('task_id')==submission['task_id'],'plan_binding':{k:v for k,v in r.get('plan',{}).items() if k!='cache_relative_root'}=={k:v for k,v in plan.items() if k!='cache_relative_root'},'diagnostic_kind':r.get('kind')=='rbf_controlled_failure_reproduction_diagnostic_v1','no_full_replay_claim':r.get('all_46_sequences_7445_events_completed') is False,'no_paper_claim':r.get('paper_performance_complete') is False}
rows=[]
for rank in r.get('ranks',[]):
 seqs=rank.get('sequences',[])
 rows.append({'rank':rank.get('rank'),'seed_matches':rank.get('seed')==3407,'world_size_matches':rank.get('world_size')==4,'sequence_count':len(seqs),'events_committed':rank.get('events_committed'),'prefix_104_committed':len(seqs)==1 and seqs[0].get('expected_events')==104 and seqs[0].get('committed_events')==104,'producer_failure':[s.get('failure') for s in seqs],'factor_parity':[s.get('factor_parity') for s in seqs]})
print(json.dumps({'receipt_sha256':hashlib.sha256(a.receipt.read_bytes()).hexdigest(),'checks':checks,'ranks':rows,'producer_failure':r.get('failure'),'independent_SQLite_readback_required':True,'scientific_acceptance':False},ensure_ascii=False,indent=2))
