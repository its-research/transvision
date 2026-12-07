"""Current six checkpoint/weight byte identities; reuse original numeric reports.
No Torch/model load,array recomputation,training,large cache scan or network.
"""
from pathlib import Path
import datetime,hashlib,json,tarfile
P=Path(__file__).resolve().parent
DOC=P.parent.parent

def ref(p):
 p=Path(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=h.hexdigest())
def read(p,expected):
 pin=ref(p);assert pin['sha256']==expected;return json.loads(Path(p).read_bytes()),pin
def checked_foundation(mapping,path):
 pin=mapping[str(path)];value,actual=read(path,pin['sha256']);assert actual['bytes']==pin['bytes'];return value,actual

def main():
 sp=DOC/'C-SPD-current-model-teacher-applicability-20261027';vp=DOC/'BC-current-V2V-input-model-applicability-20261027'
 st,stpin=read(sp/'terminal-SPD-current-model-teacher-readback.json','f7802962600544642766185ded864b35b6a6769cbad8c82f73072a46048dcd64')
 vt,vtpin=read(vp/'current-byte-bridge-v1/terminal-current-source-and-byte-readback.json','ff1d6b2939deddc4a21ee48f2086ef7929b4af739adfa22443b6a1336fc4c85d')
 sr,srpin=read(st['current_full_byte_bridge']['path'],st['current_full_byte_bridge']['sha256']);vr,vrpin=read(vt['result_path'],vt['result_sha256'])
 assert sr['qualified_existing_rows']==677744 and vt['model_training_rows_previously_accepted']==2364754
 rows=[];proofs=[]
 for row in sr['seeds']:
  seed=row['seed'];foundation=sr['foundation_files_SHA_readback'];ckpaths=[Path(k) for k,v in foundation.items() if v['sha256']==row['checkpoint_sha256']];assert len(ckpaths)==1
  ck,ckpin=checked_foundation(foundation,ckpaths[0]);assert ck['seed']==seed and ck['dataset']=='spd' and ck['data_split']=='train'
  assert not ck['fixture'] and not ck['labels_in_model_inputs'] and not ck['validation_or_test_selection']
  archive=ckpaths[0].parent/'identity-training';expected=foundation[str(archive)];arpin=ref(archive);assert arpin['bytes']==expected['bytes'] and arpin['sha256']==expected['sha256']
  members={v['member']:v for v in row['weights_archive_members_full_SHA_readback']};actual=[]
  with tarfile.open(archive,'r:*') as tar:
   regular={m.name:m for m in tar.getmembers() if m.isfile()};assert set(regular)==set(members)
   for name,pin in members.items():
    member=regular[name];assert member.size==pin['bytes'] and not member.issym() and not member.islnk()
    h=hashlib.sha256();stream=tar.extractfile(member)
    for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    assert h.hexdigest()==pin['sha256'];actual.append(dict(member=name,bytes=member.size,sha256=h.hexdigest()))
  weight=next(v for v in actual if v['member'].endswith('/weights.pt'));assert weight['sha256']==row['weights_sha256']==ck['weights']['sha256']
  assert ck['model_sha256']==row['model_sha256']
  flags=row['metadata_flags_preserved'];assert all(ck[k]==v for k,v in flags.items())
  assert flags['exact_joint_nll'] is False and flags['local_partial_label_objective'] is True and flags['paper_eligible'] is False
  rows.append(dict(dataset='spd',seed=seed,current_checkpoint=ckpin,current_weight_archive=arpin,current_weight_member=weight,model_sha256=row['model_sha256'],previously_qualified_numeric_rows=row['rows_previously_independently_accepted'],previous_numeric_scope='original46 sequence train final-refit factors;not independent physical examples',selection=ck['selection'],selected_epoch=ck['selected_epoch'],metadata_flags_preserved=flags,frozen_cache_identity=ck['frozen_cache_identity'],current_teacher_source_compatibility_previously_bound=seed in st['teacher_seeds_bound'],new_training_inferred=False,formal_G_H_runtime_accepted=False))
  proofs.append(dict(archive=arpin,all_registered_members_rehashed=actual))
 for row in vr['seeds']:
  seed=row['seed'];foundation=vr['foundation_evidence_full_SHA_readback'];paths=[Path(k) for k,v in foundation.items() if v['sha256']==row['checkpoint_sha256']];assert len(paths)==1
  ck,ckpin=checked_foundation(foundation,paths[0]);assert ck['dataset']=='v2v4real' and ck['seed']==seed and ck['data_split']=='train'
  weight=paths[0].parent/ck['weights']['path'];wref=ref(weight);assert wref['sha256']==row['weights_sha256']==ck['weights']['sha256'] and ck['model_sha256']==row['model_sha256']
  assert not ck['fixture'] and not ck['labels_in_model_inputs'] and not ck['validation_or_test_selection'] and ck['train_test_overlap_disclosed']
  flags=row['selection_metadata'];assert all(ck[k]==v for k,v in flags.items())
  assert flags['exact_joint_nll'] is False and flags['local_partial_label_objective'] is True and flags['paper_eligible'] is False
  assert row['training_sequences']==32 and row['test_frames_full_metadata_and_array_SHA_readback']==3986 and row['original_execution_units_bound']==27 and row['CPU_and_CUDA_acceptance_current_checkpoint_bound']
  rows.append(dict(dataset='v2v4real',seed=seed,current_checkpoint=ckpin,current_weights=wref,model_sha256=row['model_sha256'],previously_qualified_numeric_rows=row['full_training_numeric_rows_previously_accepted'],previous_numeric_scope='original32 sequence train checkpoint forward rows;not held-out physical examples',selection=ck['selection'],selected_epoch=ck['selected_epoch'],metadata_flags_preserved=flags,frozen_cache_identity=ck['frozen_cache_identity'],official_test_cache_manifest_sha256=row['current_official_test_cache_manifest_sha256'],original_execution_units_bound=27,official_test_frames_per_seed=3986,known_train_test_overlap_disclosed=True,new_training_inferred=False,formal_G_H_runtime_accepted=False))
 motion_path=DOC/'v2v-full-replay-inputs-20261011/motion-cache-digest-chain-current.json';cov_path=DOC/'v2v-full-replay-inputs-20261011/motion-model-covariance-independent-current.json'
 motion,mpin=checked_foundation(vr['foundation_evidence_full_SHA_readback'],motion_path);cov,cpin=checked_foundation(vr['foundation_evidence_full_SHA_readback'],cov_path)
 cohorts={(r['seed'],r['split']):r for r in motion['cohorts']};assert len(cohorts)==6 and set(cohorts)=={(s,d) for s in (1337,2027,3407) for d in ('train','official_test')}
 for row in vr['seeds']:
  seed=row['seed'];assert row['current_official_test_cache_manifest_sha256']==cohorts[seed,'official_test']['cache_manifest_sha256']
  assert cohorts[seed,'official_test']['model_sha256']==cohorts[seed,'train']['model_sha256']
  case=next(v for v in cov['cohorts'] if v['seed']==seed);assert case['train_test_model_bytes_identical'] and case['model_sha256']==cohorts[seed,'train']['model_sha256']
  assert case['unmatched_velocity_is_population_prior_not_measurement']
 assert sum(r['previously_qualified_numeric_rows'] for r in rows if r['dataset']=='spd')==677744
 assert sum(r['previously_qualified_numeric_rows'] for r in rows if r['dataset']=='v2v4real')==2364754
 assert len({r['model_sha256'] for r in rows})==6
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='BC_existing_six_models_current_weight_byte_registry_and_paper_claim_limits_v1',source_bridges=dict(SPD_terminal=stpin,V2V_terminal=vtpin,SPD_full_bridge=srpin,V2V_full_bridge=vrpin),current_models=rows,SPD_archive_member_complete_readbacks=proofs,V2V_original_motion_digest_map=mpin,V2V_original_covariance_numeric_report=cpin,V2V_motion_cohorts=list(cohorts.values()),row_totals_across_seed_instances=dict(spd=677744,v2v4real=2364754),official_test_count_boundary=dict(original_sequences_per_seed=9,frames_per_seed=3986,seed_instances=3,sum_frames_across_seed_instances=11958,not11958_independent_test_frames=True,all81_replays_not_accepted=True),reuse_decisions=['Retain each dataset/seed original admitted identity weights when input/source/cache bindings match;no duplicate training from paper_eligible metadata flag alone.','SPD1337/3407 current teacher source joins retain original independent target/factor gates;SPD2027 requires full remaining replay.','V2V current81 input-unit identities already bridge to original checkpoints;state-work-cap failure is not evidence to retrain identity model.','Unrestricted weights do not authorize transferring unrestricted priority targets into restricted H support;restricted teacher/priority remain separate.'],paper_claim_limits=['Local partial-label identity objective is not exact joint NLL.','No model probability-calibration or true posterior guarantee inferred from forward parity.','paper_eligible false and strict_pipeline_isolated_selection flags preserved for every dataset/seed.','Original train-only selection/split overlap limitations and official_test naming remain explicit.'],large_cache_or_array_or_covariance_recomputed_this_turn=False,new_training_forward_or_teacher_execution=False,old_forward_qualification_not_new_numeric_qualification=True,all_G_H_methods_and_B_C_complete=False,full_A_K_complete=False,existing_jobs_and_sources_preserved=True)
 with (P/'current-six-model-registry-and-limits.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(path=str(P/'current-six-model-registry-and-limits.json'),current_checkpoints=6,current_weight_byte_identities=6,new_forward_or_training=False)))
if __name__=='__main__':main()
