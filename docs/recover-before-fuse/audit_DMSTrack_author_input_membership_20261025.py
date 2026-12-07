"""Bind native author-provided GT/detection assets; do not regenerate or track."""
from pathlib import Path
import ast,collections,datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse');F=B/'native-protocol-fingerprints-20261025';fp=F/'parser-v2/protocol-fingerprints.json';f=json.loads(fp.read_text());bp=next(Path(x['path']) for x in f['source_pins'] if x['path'].endswith('/actual-full-GPU-remote-binding.json'));binding=json.loads(bp.read_text());assert hashlib.sha256(bp.read_bytes()).hexdigest()==next(x['sha256'] for x in f['source_pins'] if x['path']==str(bp));S=B/'artifacts/rbf-public-author-native-asset-acquisition-20261006T214405929601Z/native-source/DMSTrack'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
def verify_author(rel):
 p=S/rel;raw=p.read_bytes();e=binding['original_source_files'][rel];assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==e['git_blob_oid'];return {'relative_path':rel,**pin(p),'git_blob_oid':e['git_blob_oid']}
prevp=F/'DMSTrack-native-ignore-profile/review.json';prev=json.loads(prevp.read_text());gtpin=next(x for x in prev['actual_metric_input_pins'] if x['path'].endswith('/ground_truth.jsonl'));gp=Path(gtpin['path']);assert sha(gp)==gtpin['sha256'];actual={};actualrows=[json.loads(x) for x in gp.read_text().splitlines()]
for row in actualrows:
 for obj in row['objects']:
  key=(row['sequence_id'],row['frame_index'],int(obj['track_id']));assert key not in actual;actual[key]=obj
assert len(actualrows)==1993 and len(actual)==31419
seen=set();gtfiles=[];maxdelta=0;persequence=[]
for i in range(9):
 sid=f'{i:04d}';rel=f'AB3DMOT/scripts/KITTI/v2v4real_val_label/{sid}.txt';gtfiles.append(verify_author(rel));count=0
 for line in (S/rel).read_text().splitlines():
  if not line.strip():continue
  a=line.split();assert len(a)==17 and a[2].lower()=='car';key=(sid,int(a[0]),int(a[1]));assert key in actual and key not in seen;seen.add(key);o=actual[key];assert o['class_label']=='vehicle' and [float(x) for x in a[6:10]]==o['bbox_2d'];want=[float(x) for x in a[10:17]];assert len(o['box_hwlxyzry'])==7;delta=max(abs(x-y) for x,y in zip(want,o['box_hwlxyzry']));assert delta==0;maxdelta=max(maxdelta,delta);count+=1
 persequence.append({'sequence':sid,'GT_objects':count})
assert seen==set(actual)
detname=binding['native_argv'][binding['native_argv'].index('--det_name')+1];assert detname=='multi_sensor_differentiable_kalman_filter';prefix=f'AB3DMOT/data/v2v4real/detection/{detname}_Car_val/';keys=sorted(k for k in binding['original_source_files'] if k.startswith(prefix));assert len(keys)==18;detfiles=[]
for rel in keys:
 row=verify_author(rel);row['nonempty_rows']=sum(bool(x.strip()) for x in (S/rel).read_text().splitlines());detfiles.append(row)
sourcefiles=[verify_author(x) for x in ['DMSTrack/main_dkf.py','AB3DMOT/scripts/KITTI/evaluate.py','V2V4Real/opencood/data_utils/datasets/__init__.py','V2V4Real/opencood/data_utils/post_processor/base_postprocessor.py']]
tree=ast.parse((S/'V2V4Real/opencood/data_utils/datasets/__init__.py').read_text());GT_RANGE=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='GT_RANGE' for x in n.targets)));assert GT_RANGE==[-100,-40,-5,100,40,3]
tree=ast.parse((S/'V2V4Real/opencood/data_utils/post_processor/base_postprocessor.py').read_text());ranges=[{'line':n.lineno,'expression':ast.unparse(n)} for n in ast.walk(tree) if isinstance(n,ast.IfExp) and ast.unparse(n.orelse)=='GT_RANGE'];assert any(x['expression']=="self.params['anchor_args']['cav_lidar_range'] if self.train else GT_RANGE" for x in ranges)
report={'at':datetime.datetime.now().astimezone().isoformat(),'author_commit':binding['author_commit'],'actual_runtime_binding':pin(bp),'actual_metric_input':pin(gp),'prior_native_filter_review':pin(prevp),'all9_author_native_GT_files':gtfiles,'all18_author_native_detection_files':detfiles,'author_source_pins':sourcefiles,'actual_GT_membership':{'frames':1993,'sequences':9,'objects':31419,'all_identity_frame_and_box_rows_match_author_native_val_labels':True,'max_box_absolute_difference':maxdelta,'no_additional_GT_crop_introduced_in_metric_input_export':True,'per_sequence':persequence},'actual_native_detection_branch':{'CLI_det_name':detname,'provided_detector_directories':['ego','1'],'file_count':18,'all_actual_frozen_source_git_blobs_match':True,'detector_or_feature_generation_rerun':False},'declared_upstream_GT_generator_contract':{'GT_RANGE':GT_RANGE,'evaluation_range_selection':ranges,'source_rule_is_not_claim_of_newly_reconstructed_asset_generation':True,'do_not_apply_this_list_directly_as_native_KITTI_axes_without_bound_conversion':True},'scope':{'actual_benchmark_membership_is_defined_here_by_bound_author_native_assets':True,'GT_or_detection_generation_replayed':False,'upstream_generation_history_newly_proven':False,'no_SPD_ROI_substitution':True,'original_evaluator_ignore_rules_preserved':True,'metric_engine_or_model_rerun':False,'same_input_or_resource_equivalence':False,'full_J_complete':False,'teacher_modified':False}}
out=F/'DMSTrack-author-native-input-membership';out.mkdir(exist_ok=False);(out/'review.json').write_text(json.dumps(report,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'review':str(out/'review.json'),'sha256':sha(out/'review.json'),'GT_objects':len(actual),'box_difference':maxdelta,'original_detection_files':len(detfiles),'declared_GT_RANGE':GT_RANGE,'upstream_generation_rerun':False}))
