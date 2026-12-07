"""Parse source/JSON only; no neural model, metric, pickle, or native-code rerun."""
from pathlib import Path
from collections import Counter
import ast,datetime,hashlib,json,statistics,zipfile
B=Path('/Volumes/Data/test/recover-before-fuse')
D=B/'local-workspace/transvision/docs/recover-before-fuse'
OUT=B/'native-protocol-fingerprints-20261025/parser-v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def safe_value(n,values):
 if isinstance(n,ast.Constant):return n.value
 if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):
  value=safe_value(n.operand,values);assert type(value) in (int,float);return -value if isinstance(n.op,ast.USub) else value
 if isinstance(n,ast.Name) and n.id in values:return values[n.id]
 if isinstance(n,(ast.List,ast.Tuple)):return [safe_value(x,values) for x in n.elts]
 if isinstance(n,ast.Dict):return {safe_value(k,values):safe_value(v,values) for k,v in zip(n.keys,n.values)}
 if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Add):return safe_value(n.left,values)+safe_value(n.right,values)
 if isinstance(n,ast.JoinedStr):return ''.join(str(safe_value(x.value,values)) if isinstance(x,ast.FormattedValue) and x.format_spec is None else str(safe_value(x,values)) for x in n.values)
 raise ValueError('unsupported nonliteral source expression')
def main():
 assert not __import__('sys').flags.optimize and not OUT.exists()
 provenance=D/'native-public-method-component-reconciliation-20261019.json';rec=read(provenance);sources=[]
 for item in rec['verified_receipts']:
  p=Path(item['path']);assert sha(p)==item['sha256'];sources.append(dict(path=str(p),sha256=sha(p)))
 def component(name):return read(next(x['path'] for x in rec['verified_receipts'] if x['name']==name))
 coop=component('CoopTrack');author=component('CoopTrack/author_release');dms=component('DMSTrack');dms_report=component('DMSTrack/author_report')
 binding_path=Path(next(v['path'] for k,v in author['inputs'].items() if k.endswith('full-native-cooperative-staged-binding.json')))
 binding_spec=author['inputs'][str(binding_path)];assert sha(binding_path)==binding_spec['sha256'];binding=read(binding_path)
 source_receipt_path=Path(next(v['path'] for k,v in author['inputs'].items() if k.endswith('complete-pinned-source-independent-readback.json')));assert sha(source_receipt_path)==author['inputs'][str(source_receipt_path)]['sha256'];source_receipt=read(source_receipt_path);author_root=Path(source_receipt['source'])
 assert len(binding['original_author_files'])==127
 for name,spec in binding['original_author_files'].items():
  p=author_root/name;raw=p.read_bytes();assert len(raw)==spec['bytes'] and sha(p)==spec['sha256'];assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==spec['git_blob_oid']
 cfg_name='projects/configs_spd_coop/cooptrack/tiny_track_r50_stream_bs8_48epoch_3cls.py';cfg_path=author_root/cfg_name;values={};model=None
 for node in ast.parse(cfg_path.read_text()).body:
  if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
   name=node.targets[0].id
   if name=='model':model=node.value
   try:values[name]=safe_value(node.value,values)
   except (ValueError,TypeError,KeyError):pass
 assert values['class_names']==['car','bicycle','pedestrian'] and values['class_range']==dict(car=50,bicycle=40,pedestrian=40)
 def keyword(node,key):
  assert isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict'
  return next(x.value for x in node.keywords if x.arg==key)
 features={'model_type':safe_value(keyword(model,'type'),values),'image_backbone_type':safe_value(keyword(keyword(model,'img_backbone'),'type'),values),'image_backbone_depth':safe_value(keyword(keyword(model,'img_backbone'),'depth'),values)}
 split_path=author_root/'data/split_datas/cooperative-split-data-spd.json';split=read(split_path);train=set(split['cooperative_split']['train']);val=set(split['cooperative_split']['val']);assert len(train)==7445 and len(val)==3316 and not train&val
 assert len(split['batch_split']['train'])==46 and len(split['batch_split']['val'])==21 and not set(split['batch_split']['train'])&set(split['batch_split']['val'])
 tables=binding_path.parent/'independent-full-cooperative-detection/tables';samples=read(tables/'sample.json');scenes=read(tables/'scene.json')
 for name in ['sample.json','scene.json']:
  key=next(k for k in binding['metadata_files'] if '/CoopTrack/cooperative/' in k and k.endswith('/'+name));spec=binding['metadata_files'][key];assert (tables/name).stat().st_size==spec['bytes'] and sha(tables/name)==spec['sha256']
 assert len(samples)==3316 and len(scenes)==21 and [x['token'] for x in samples]==binding['ordered_cooperative_tokens'];assert set(x['token'] for x in samples)==val
 archive=B/'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip';assert sha(archive)=='10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1'
 with zipfile.ZipFile(archive) as z:
  vehicle_raw=z.read('V2X-Seq-SPD/vehicle-side/data_info.json');paired_raw=z.read('V2X-Seq-SPD/cooperative/data_info.json')
 vehicle={x['frame_id']:x for x in json.loads(vehicle_raw)};paired=json.loads(paired_raw);assert len(paired)==10761 and {x['vehicle_frame'] for x in paired}==train|val
 by_token={x['token']:x for x in samples};assert len(by_token)==3316
 assert {x['scene_token'] for x in samples}==set(split['batch_split']['val'])
 intervals=[];per_scene=[];rows=[]
 for scene in scenes:
  group=sorted([x for x in samples if x['scene_token']==scene['token']],key=lambda x:x['timestamp']);assert len(group)==scene['nbr_samples'];assert group[0]['token']==scene['first_sample_token'] and group[-1]['token']==scene['last_sample_token']
  for i,sample in enumerate(group):
   assert sample['prev']==(group[i-1]['token'] if i else '') and sample['next']==(group[i+1]['token'] if i+1<len(group) else '')
   raw=vehicle[sample['token']];stamp=int(sample['timestamp']);assert float(stamp)==sample['timestamp']
   assert stamp==int(raw['image_timestamp'])
   rows.append(dict(token=sample['token'],scene=scene['token'],native_evaluation_timestamp_us=stamp,raw_image_timestamp_us=int(raw['image_timestamp']),raw_pointcloud_timestamp_us=int(raw['pointcloud_timestamp'])))
  diffs=[int(c['timestamp'])-int(a['timestamp']) for a,c in zip(group,group[1:])];assert all(x>0 for x in diffs);intervals.extend(diffs);per_scene.append(dict(sequence=scene['token'],frames=len(group),first_token=group[0]['token'],last_token=group[-1]['token'],median_interval_us=statistics.median(diffs)))
 assert len(intervals)==3295
 dms_root=Path(dms['evidence']['manifest']['path']).parent;dms_bind_path=dms_root/'actual-full-GPU-remote-binding.json';dms_binding=read(dms_bind_path)
 assert dms_binding['author_commit']=='d3b9949499c8e68ea33060873bd1cb95b6d4d323' and dms_binding['official_split']=='official_test' and dms_binding['native_split_alias']=='val'
 assert dms_binding['original_native_frame_count']==1993 and dms_binding['nominal_frequency_Hz']==10
 for row in [binding_path,source_receipt_path,cfg_path,split_path,tables/'sample.json',tables/'scene.json',dms_bind_path]:sources.append(dict(path=str(row),sha256=sha(row)))
 OUT.mkdir();(OUT/'auditor-source.py').write_bytes(Path(__file__).read_bytes())
 clock=dict(frames=3316,sequences=21,within_sequence_intervals=3295,raw_image_timestamp_exact_matches=3316,raw_pointcloud_timestamp_exact_matches=sum(x['native_evaluation_timestamp_us']==x['raw_pointcloud_timestamp_us'] for x in rows),min_interval_us=min(intervals),median_interval_us=statistics.median(intervals),max_interval_us=max(intervals),reciprocal_median_interval_Hz=1e6/statistics.median(intervals),exact500000us_interval_count=sum(x==500000 for x in intervals),time_scope='Actual SHA-bound native evaluation sample/scene tables. Model infos.pkl timestamp values not loaded or newly proven here.',per_scene=per_scene,rows=rows)
 (OUT/'CoopTrack-native-evaluation-time-profile.json').write_text(json.dumps(clock,indent=2)+'\n')
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),auditor_sha256=sha(Path(__file__)),source_pins=sources,experiment_contract_path='/Users/lbin/thesis/tracking/recover-before-fuse/experiments.md',experiment_contract_sha256=sha('/Users/lbin/thesis/tracking/recover-before-fuse/experiments.md'),CoopTrack=dict(author_commit=author['author_commit'],actual_native_task=coop['original_Task_ID'],released_weight_components=author['author_weight_components'],actual_cooperative_and_INF_binding=author['actual_cooperative_and_INF_native_execution'],features=features,configured_training_annotation=values['ann_file_train'],configured_evaluation_annotation=values['ann_file_test'],publisher_split=dict(train_frames=7445,train_sequences=46,val_frames=3316,val_sequences=21,frame_and_sequence_train_val_disjoint=True,actual_ordered_execution_tokens_equal_published_val_and_evaluation_tables=True,actual_checkpoint_training_examples_not_newly_proven=True),class_names=values['class_names'],evaluation_class_distance_limits_m=values['class_range'],image_model_space_range=values['point_cloud_range'],INF_model_space_range=values['inf_point_cloud_range'],post_center_range=values['post_center_range'],evaluation_time_profile=str(OUT/'CoopTrack-native-evaluation-time-profile.json'),native_TID_LGD_seconds_per_frame=coop['native_TID_LGD_seconds_per_frame'],fixed_metric_seconds_per_frame_is_not_sampling_rate=True,native_inverse_time_interpolation_preserved=coop['native_inverse_time_interpolation_preserved'],runtime_image=binding['image'],native_car_metrics=coop['native_car_metrics'],AMOTP_unit='metres',AMOTP_direction='lower',full_native_protocol_qualification_claimed=False),DMSTrack=dict(author_commit=dms_binding['author_commit'],actual_native_task=dms['Task_ID'],actual_bound_weight_files={k:v for k,v in dms_binding['original_assets'].items() if k.endswith('.pth')},actual_feature_archive=dms_binding['original_assets']['no_fusion_keep_all.zip'],actual_feature_file_count=len(dms_binding['original_feature_files']),actual_CLI=dms_binding['native_argv'],author_main_seed=dms_binding['original_author_main_seed'],protocol=dms_report['protocol'],runtime_image=dms_binding['image'],known_train_test_overlap_disclosed=dms['known_train_test_overlap_disclosed'],AMOTP_unit='mean_3D_IoU',AMOTP_direction='higher',native_metrics=dms['native_metrics'],ROI_parameters_not_newly_inferred_from_SPD_or_output_counts=True,actual_checkpoint_training_examples_not_newly_proven=True,full_native_protocol_qualification_claimed=False),no_cross_protocol_ranking=True,no_common_input_or_resource_equivalence_claim=True,remaining_gates=['Exact original model-infos timestamp binding remains separate from evaluated sample-table timestamps.','Publisher checkpoint actual training examples and native ROI/application details require their own traceable scope; configured split alone is not proof of consumed training records.','Formal isolated resource repetitions remain incomplete; failed DMSTrack cost retry gate retained.','SparseCoop trained/original resource-qualified execution and Long-SCOPE assets remain unfinished.'],native_model_or_metric_rerun=False,teacher_modified=False,full_J_accepted=False,full_A_K_accepted=False)
 (OUT/'protocol-fingerprints.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'output':str(OUT),'CoopTrack_frames':3316,'CoopTrack_val_sequences':21,'all_published_val_execution_tokens_exact':True,'native_evaluation_clock_matches_raw_image':3316,'median_interval_us':clock['median_interval_us'],'TID_LGD_metric_seconds_per_frame':coop['native_TID_LGD_seconds_per_frame'],'native_models_or_metrics_rerun':False,'full_J_accepted':False}))
if __name__=='__main__':main()
