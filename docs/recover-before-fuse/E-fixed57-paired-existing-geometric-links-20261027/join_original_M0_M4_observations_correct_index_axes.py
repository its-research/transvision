"""Join existing SHA-qualified observations for all fixed57 witnesses; no new GT matching."""
from pathlib import Path
import collections,datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';P=Path(__file__).resolve().parent
RV=D/'stage1-mechanism-evidence-revalidation-20261021T202912.json'
W=B/'artifacts/rbf-stage1-full-paired-score-intervention-identification-20261007T100540604898Z/independent-complete-birth-only-counterfactual-and-observable-error-effect.json'
E=B/'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
GT=B/'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/evaluator-only-ground-truth/ground-truth.jsonl'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not __import__('sys').flags.optimize
 assert sha(RV)=='2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
 rv=json.loads(RV.read_bytes());pins=rv['files_read_back'];assert sha(W)==pins[str(W)]['sha256'];witnesses=json.loads(W.read_bytes())['first_changed_output_birth_only_witnesses'];assert len(witnesses)==57 and sum(len(w['changed_births']) for w in witnesses)==120
 wanted={(w['seed'],w['sequence_id'],w['frame_id']):w for w in witnesses};assert len(wanted)==57
 # Existing episode audit already checks GT/protocol. Verify the input GT SHA without using it for inference.
 assert sha(GT)=='94908e0010003b42a5ed2c35ccc894005fe8d40cadfe57653871bbd95e0a9a76'
 global_frames=[];sequence_frames=collections.defaultdict(list);local_indices={}
 for line in GT.open():
  frame=json.loads(line);key=(frame['sequence_id'],frame['frame_id']);assert key not in local_indices
  global_frames.append(key);local_indices[key]=len(sequence_frames[key[0]]);sequence_frames[key[0]].append(key[1])
 assert len(global_frames)==3316 and len(sequence_frames)==21
 for w in witnesses:assert global_frames[w['frame_index']]==(w['sequence_id'],w['frame_id'])
 auditor=B/'source-freezes/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z/tools/event_track_v2x/audit_stage1_identity_episodes.py';auditor_sha=sha(auditor)
 observations={};source=[]
 for seed in (1337,2027,3407):
  for method in ('M0','M4'):
   root=E/f'{method}-seed-{seed}'/'full-native-audit';receipt=root/'episode-receipt.json';file=root/'identity-observations.jsonl'
   for p in (receipt,file):assert p.stat().st_size==pins[str(p)]['bytes'] and sha(p)==pins[str(p)]['sha256']
   rc=json.loads(receipt.read_bytes());assert rc['full_native_output_GT_diagnostic_alignment_verified'] and rc['original_strict_replay_pass']
   assert rc['source_correspondence_is_geometric_diagnostic'] and rc['physical_source_identity_proven'] is False and rc['causal_effect_identified'] is False
   assert rc['input_sha256'][str(GT)]=='94908e0010003b42a5ed2c35ccc894005fe8d40cadfe57653871bbd95e0a9a76'
   assert rc['input_sha256'][str(auditor)]==auditor_sha
   assert rc['output_files'][file.name]=={'bytes':file.stat().st_size,'sha256':pins[str(file)]['sha256']}
   h=hashlib.sha256()
   with file.open('rb') as f:
    for raw in f:
     h.update(raw);row=json.loads(raw);key=(seed,row['sequence_id'],row['frame_id'])
     if key not in wanted:continue
     w=wanted[key];commit=w[method+'_prediction_commit_sha256'];assert row['prediction_commit_sha256']==row['event_links']['prediction_commit_sha256']==commit and row['frame_index']==local_indices[(row['sequence_id'],row['frame_id'])]
     k=(seed,method,row['sequence_id'],row['frame_id'],row['GT_identity']);assert k not in observations
     observations[k]={'GT_identity':row['GT_identity'],'label':row['label'],'reason':row.get('reason'),'prediction_id':row['event_links']['prediction_id'],'correspondence':row['event_links']['actual_output_GT_correspondence'],'observation_line_sha256':hashlib.sha256(raw).hexdigest(),'prediction_commit_sha256':commit}
   assert h.hexdigest()==pins[str(file)]['sha256'] and sha(receipt)==pins[str(receipt)]['sha256']
   source.extend({'path':str(p),'sha256':pins[str(p)]['sha256'],'bytes':pins[str(p)]['bytes']} for p in (receipt,file))
 cases=[];counts=collections.Counter();m4links=0;m0links=0;paired_anchor=collections.Counter()
 for w in witnesses:
  rows=[];seed,sid,fid=w['seed'],w['sequence_id'],w['frame_id']
  for birth in w['changed_births']:
   links={}
   for method in ('M0','M4'):
    pred=birth[method+'_birth_track_id'];matches=[]
    if pred is not None:
     for (s,m,seq,frame,gid),obs in observations.items():
      if (s,m,seq,frame)==(seed,method,sid,fid) and obs['prediction_id']==pred and obs['correspondence']['status']=='unique':
       assert obs['correspondence']['other']==pred;matches.append(obs)
    assert len(matches)<=1;links[method]=matches
   m0links+=bool(links['M0']);m4links+=bool(links['M4'])
   changed=bool(birth['M0_birth'])!=bool(birth['M4_birth_track_id']);counts['birth_decision_changed' if changed else 'birth_decision_same']+=1
   counterparts=[]
   for method,other in [('M0','M4'),('M4','M0')]:
    for anchor in links[method]:
     counterpart=observations.get((seed,other,sid,fid,anchor['GT_identity']))
     if counterpart is None:status='counterpart_observation_absent'
     else:status='counterpart_'+counterpart['correspondence']['status']
     if method=='M0':paired_anchor[status]+=1
     counterparts.append({'anchor_method':method,'GT_identity':anchor['GT_identity'],'counterpart_method':other,'existing_observation':counterpart,'status':status})
   rows.append({'original_changed_birth':birth,'birth_acceptance_changed':changed,'original_M0_existing_geometric_links':links['M0'],'original_M4_existing_geometric_links':links['M4'],'counterpart_existing_GT_observations':counterparts})
  cases.append({'seed':seed,'sequence_id':sid,'frame_id':fid,'frame_index':w['frame_index'],'M0_prediction_commit_sha256':w['M0_prediction_commit_sha256'],'M4_prediction_commit_sha256':w['M4_prediction_commit_sha256'],'all_previous_complete_output_states_equal':w['all_previous_complete_output_states_equal'],'all_current_nonbirth_tracks_equal':w['all_current_nonbirth_tracks_equal'],'all_current_assignments_equal':w['all_current_assignments_equal'],'changed_births':rows})
 assert m4links==6 and len(cases)==57 and sum(len(c['changed_births']) for c in cases)==120
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'revalidation_sha256':sha(RV),'witness_report_sha256':sha(W),'source_bindings':source,'fixed_witnesses':57,'changed_birth_records':120,'existing_M0_links':m0links,'existing_M4_links':m4links,'birth_decision_record_counts':dict(counts),'M0_anchor_counterpart_status_counts':dict(paired_anchor),'cases':cases,'selection_unchanged':True,'index_semantics_original_auditor_sha256':auditor_sha,'frame_index_axes':'Witness global GT-stream index; observation per-sequence index; both checked against the same SHA-bound GT frame order','new_matching_replay_or_numeric_execution':False,'GT_fed_to_inference':False,'physical_identity_or_recovery_truth_proven':False,'branch_frontier_recovery_and_current_decision_change_proven':False,'official_FP_FN_change_not_inferred_from_diagnostic_status':True,'full_E_F_K_accepted':False,'full_A_K_complete':False}
 output=P/'all57-existing-paired-M0-M4-geometric-links-correct-index-axes.json'
 with output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 assert json.loads(output.read_bytes())==result
 print(json.dumps({k:result[k] for k in ['fixed_witnesses','changed_birth_records','existing_M0_links','existing_M4_links','birth_decision_record_counts','M0_anchor_counterpart_status_counts','branch_frontier_recovery_and_current_decision_change_proven']}))
if __name__=='__main__':main()
