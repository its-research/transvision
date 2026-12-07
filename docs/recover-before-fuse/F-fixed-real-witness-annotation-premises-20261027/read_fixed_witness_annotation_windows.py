"""Read preselected train witness annotations only; no model, matching, or causal claims."""
from pathlib import Path
import hashlib,json,zipfile,datetime,collections
P=Path(__file__).resolve().parent;B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse'
ARCHIVE=B/'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip';ARCHIVE_SHA='10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1'
CASES=[('protocol-eligible-real-train-witness-0001-135-20261025','aac12d87187fc9f6cc3a243033e293f96194a7dea3a7bba5b434d743652103f1',1337,135,'c70e6fa7a02486e5bb118baac8a8b94916c21fe28fd241208c421c5c227abb36'),('seed3407-protocol-eligible-witness-0001-16-20261025','a9730b6662438ac1b1bf30fbe221a28633306d7c4ecac303a26137a7a8b82102',3407,16,'b8be30dc8be87267d41e0d892a46f527b9fb487fb04ab134fc2932d3330e7752')]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def main():
 assert sha(ARCHIVE)==ARCHIVE_SHA;cases=[];bindings=[]
 with zipfile.ZipFile(ARCHIVE) as z:
  for dirname,indexsha,seed,event,diagsha in CASES:
   root=B/dirname;index=root/'complete-limited-case-evidence-index.json';assert sha(index)==indexsha;idx=json.loads(index.read_bytes())
   geometry=root/'posthoc-fixed-protocol-geometry/single-frame-conditional-geometric-diagnostic.json';grec=next(x for x in idx['evidence'] if Path(x['path'])==geometry);assert sha(geometry)==grec['sha256'];g=json.loads(geometry.read_bytes());assert g['sequence']=='0001' and g['event_ordinal']==event and g['selected_case_before_GT_quality']
   targets=g['recovered_target_geometric_matches'];ids=sorted({x['GT_id'] for x in targets});diag=D/f'SPD-seed{seed}-full-train-GT-assignment-diagnostic-current.json';assert sha(diag)==diagsha;seq=next(x for x in json.loads(diag.read_bytes())['results'] if x['sequence']=='0001');window=[x for x in seq['events'] if event-3<=x['event']<=event];assert len(window)==4
   frames=[]
   for row in window:
    member='V2X-Seq-SPD/cooperative/label/'+row['frame']+'.json';raw=z.read(member);digest=hashlib.sha256(raw).hexdigest();assert digest==row['members_sha256']['GT'];labels=json.loads(raw);assert len({x['track_id'] for x in labels})==len(labels);byid={x['track_id']:x for x in labels}
    selected=[]
    for tid in ids:
     a=byid.get(tid)
     if a is None:selected.append({'GT_track_id':tid,'present':False});continue
     fields=['type','occluded_state','truncated_state','from_side','veh_track_id','inf_track_id','veh_frame_id','inf_frame_id','veh_pointcloud_timestamp','inf_pointcloud_timestamp','2d_box']
     selected.append({'GT_track_id':tid,'present':True,'original_annotation_fields':{k:a[k] for k in fields if k in a},'fields_missing':[k for k in fields if k not in a]})
    frames.append({'event':row['event'],'frame':row['frame'],'archive_member':member,'member_bytes':len(raw),'member_sha256':digest,'targets':selected})
   summaries=[]
   for tid in ids:
    history=[next(a for a in f['targets'] if a['GT_track_id']==tid) for f in frames];summaries.append({'GT_track_id':tid,'present_all_four_annotations':all(a['present'] for a in history),'raw_occluded_state_sequence':[a.get('original_annotation_fields',{}).get('occluded_state') for a in history],'raw_truncated_state_sequence':[a.get('original_annotation_fields',{}).get('truncated_state') for a in history],'source_side_sequence':[a.get('original_annotation_fields',{}).get('from_side') for a in history]})
   cases.append({'seed':seed,'sequence':'0001','event':event,'fixed_case_index_sha256':indexsha,'existing_recovered_output_to_GT_geometric_links':targets,'unmatched_recovered_outputs_not_assigned_a_GT':True,'annotation_window':frames,'target_summaries':summaries,'existing_selected_match_count':g['selected_actual_frame']['matched_pairs'],'existing_control_match_count':g['same_state_one_component_control']['matched_pairs'],'new_matching_or_alternate_trajectory_executed':False})
   bindings.extend([{'path':str(f),'sha256':sha(f),'bytes':f.stat().st_size} for f in [index,geometry,diag]])
 assert sha(ARCHIVE)==ARCHIVE_SHA
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'archive':{'path':str(ARCHIVE),'bytes':ARCHIVE.stat().st_size,'sha256':ARCHIVE_SHA},'source_evidence':bindings,'cases':cases,'selection':'Reuse the two previously frozen first protocol-eligible train witnesses; no effect-based rescreening','raw_occlusion_code_semantics_newly_asserted':False,'camera_annotation_codes_equated_to_LiDAR_invisibility':False,'occlusion_caused_recovery_proven':False,'physical_crossing_proven':False,'causal_recovery_advantage_proven':False,'GT_fed_to_model_or_tracker':False,'new_model_matching_or_replay_executed':False,'full_F_accepted':False,'full_A_K_complete':False,'scope':'Original annotation field presence/history under source SHA, not proof of physical visibility mechanism or recovery benefit.'}
 out=P/'fixed-two-witness-annotation-windows-once.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'cases':[{'seed':c['seed'],'event':c['event'],'targets':c['target_summaries'],'matched_pairs_selected_control':[c['existing_selected_match_count'],c['existing_control_match_count']]} for c in cases],'physical_occlusion_causality_proven':False,'full_F_accepted':False},ensure_ascii=False))
if __name__=='__main__':main()
