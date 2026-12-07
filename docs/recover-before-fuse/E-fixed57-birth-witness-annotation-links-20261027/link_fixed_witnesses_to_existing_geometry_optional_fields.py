"""All57 pre-existing witnesses, source-bound geometric links and raw annotation windows. No new matching."""
import collections,datetime,hashlib,json,zipfile
from pathlib import Path
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';P=Path(__file__).resolve().parent
REVALIDATION=D/'stage1-mechanism-evidence-revalidation-20261021T202912.json'
WITNESSES=B/'artifacts/rbf-stage1-full-paired-score-intervention-identification-20261007T100540604898Z/independent-complete-birth-only-counterfactual-and-observable-error-effect.json'
EPISODES=B/'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
GT=B/'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/evaluator-only-ground-truth/ground-truth.jsonl'
ZIP=B/'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert sha(REVALIDATION)=='2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
 rv=json.loads(REVALIDATION.read_bytes());assert sha(WITNESSES)==rv['files_read_back'][str(WITNESSES)]['sha256']
 assert sha(GT)=='94908e0010003b42a5ed2c35ccc894005fe8d40cadfe57653871bbd95e0a9a76'
 assert sha(ZIP)=='10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1'
 allw=json.loads(WITNESSES.read_bytes())['first_changed_output_birth_only_witnesses'];assert len(allw)==57 and sum(len(w['changed_births']) for w in allw)==120
 classes={(r['seed'],r['sequence_id'],r['frame_id']):r['category'] for r in rv['classified_stored_witnesses']};assert len(classes)==57
 frames=collections.defaultdict(list);global_frames=[]
 for line in GT.open():
  row=json.loads(line);frames[row['sequence_id']].append(row['frame_id']);global_frames.append((row['sequence_id'],row['frame_id']))
 assert sum(map(len,frames.values()))==3316 and len(frames)==21
 wanted={};matches=collections.defaultdict(list);bindings=[]
 for w in allw:
  key=(w['seed'],w['sequence_id'],w['frame_id']);assert key in classes
  assert global_frames[w['frame_index']]==(w['sequence_id'],w['frame_id'])
  for birth in w['changed_births']:
   wanted[(w['seed'],w['sequence_id'],w['frame_id'],birth['M4_birth_track_id'])]=w['M4_prediction_commit_sha256']
 for seed in [1337,2027,3407]:
  root=EPISODES/f'M4-seed-{seed}'/'full-native-audit';receipt=root/'episode-receipt.json';rc=json.loads(receipt.read_bytes());assert rc['full_native_output_GT_diagnostic_alignment_verified'] and rc['original_strict_replay_pass']
  file=root/'identity-observations.jsonl';record=rc['output_files'][file.name];assert file.stat().st_size==record['bytes'] and sha(file)==record['sha256']
  assert rc['input_sha256'][str(GT)]==sha(GT)
  for line in file.open():
   obs=json.loads(line);key=(seed,obs['sequence_id'],obs['frame_id'],obs['event_links']['prediction_id'])
   if key not in wanted:continue
   corr=obs['event_links']['actual_output_GT_correspondence'];assert obs['prediction_commit_sha256']==wanted[key] and obs['event_links']['prediction_commit_sha256']==wanted[key]
   assert corr['status']=='unique' and corr['other']==key[-1]
   matches[key].append({'GT_identity':obs['GT_identity'],'original_geometric_correspondence':corr,'global_identity_observation_label':obs['label'],'reason':obs.get('reason'),'original_reason_field_present':'reason' in obs,'original_observation_line_sha256':hashlib.sha256(line.encode()).hexdigest()})
  bindings.extend([{'path':str(f),'sha256':sha(f),'bytes':f.stat().st_size} for f in [receipt,file]])
 cases=[];status=collections.Counter();members={};category_status=collections.defaultdict(collections.Counter)
 with zipfile.ZipFile(ZIP) as z:
  for w in allw:
   category=classes[w['seed'],w['sequence_id'],w['frame_id']];births=[]
   for birth in w['changed_births']:
    key=(w['seed'],w['sequence_id'],w['frame_id'],birth['M4_birth_track_id']);linked=matches.get(key,[]);kind='no_existing_geometric_link' if not linked else 'one_existing_geometric_link' if len(linked)==1 else 'multiple_existing_geometric_links';status[kind]+=1;category_status[category][kind]+=1
    histories=[]
    for link in linked:
     history=[]
     # Four existing evaluation frames ending at this fixed output; never search a later frame for a favorable link.
     index=frames[w['sequence_id']].index(w['frame_id']);window=frames[w['sequence_id']][max(0,index-3):index+1]
     for fid in window:
      member='V2X-Seq-SPD/cooperative/label/'+fid+'.json';raw=z.read(member);labels=json.loads(raw);assert len({r['track_id'] for r in labels})==len(labels);obj=next((r for r in labels if r['track_id']==link['GT_identity']),None)
      members[member]={'member':member,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
      fields=['type','occluded_state','truncated_state','from_side','veh_track_id','inf_track_id']
      history.append({'frame_id':fid,'present_in_original_annotation':obj is not None,'raw_fields':{k:obj[k] for k in fields if k in obj} if obj is not None else {}})
     assert history[-1]['present_in_original_annotation']
     histories.append({'GT_identity':link['GT_identity'],'preceding_evaluation_frame_annotation_history':history})
    births.append({'original_changed_birth':birth,'existing_geometric_link_status':kind,'existing_geometry_links':linked,'original_annotation_histories':histories})
   cases.append({'seed':w['seed'],'sequence_id':w['sequence_id'],'frame_id':w['frame_id'],'frame_index':w['frame_index'],'original_witness_category':category,'M4_prediction_commit_sha256':w['M4_prediction_commit_sha256'],'changed_births':births})
 assert len(cases)==57 and sum(status.values())==120
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'witness_report_sha256':sha(WITNESSES),'revalidation_sha256':sha(REVALIDATION),'GT_stream_sha256':sha(GT),'original_GT_zip_sha256':sha(ZIP),'source_bindings':bindings,'cases':cases,'witnesses':57,'changed_birth_records':120,'geometric_link_status_counts':dict(status),'by_original_witness_category':{k:dict(v) for k,v in category_status.items()},'annotation_member_readback':list(members.values()),'selection':'All57 original first-output witnesses retained including17 within-tolerance score-only cases; no effect-based rescreening','new_matching_or_replay_executed':False,'geometric_links_are_physical_identity_or_recovery_truth':False,'raw_occluded_codes_equated_to_LiDAR_visibility':False,'physical_occlusion_causality_proven':False,'GT_fed_to_inference':False,'full_E_or_F_or_K_accepted':False,'full_A_K_complete':False}
 assert sha(ZIP)==result['original_GT_zip_sha256']
 out=P/'all57-existing-geometric-links-and-original-annotation-windows.json'
 with out.open('x') as f:f.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 assert json.loads(out.read_bytes())==result
 print(json.dumps({k:result[k] for k in ['witnesses','changed_birth_records','geometric_link_status_counts','by_original_witness_category','new_matching_or_replay_executed','physical_occlusion_causality_proven']}))
if __name__=='__main__':main()
