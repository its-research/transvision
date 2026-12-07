from pathlib import Path
import json,hashlib,sqlite3,datetime,shutil
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');B=Path('/Volumes/Data/test/recover-before-fuse/artifacts/spd-official-train-source-20260930');Q=P/'F0080-selected9D-input-preparation-20261031T115018';D=P/('F0080-posthoc-source-routing-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'));D.mkdir();shutil.copy2(__file__,D/'inspect_source_metadata_only.py')
def ref(path):
 path=Path(path).resolve();b=path.read_bytes();return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(path):return json.loads(Path(path).read_bytes())
def checked(path,pin):
 p=ref(path);assert p['bytes']==pin['bytes'] and p['sha256']==pin['sha256'];return p
inventory_path=B/'verified-inventory/verified-inventory.bin';invread=load(B/'verified-inventory/readback.json');ip=checked(inventory_path,invread);inventory={x['path']:x for x in load(inventory_path)['entries']};root=B/'materialized-inputs/inputs';mp=checked(root/'input-manifest.json',inventory['inputs/input-manifest.json']);manifest=load(root/'input-manifest.json');assert manifest['cohort']=='full-train' and '0080' in manifest['fit_sequence_ids'] and not manifest['official_val_read'] and not manifest['test_or_test_A_read'];infos={};info_pins={}
for side in ['vehicle-side','infrastructure-side']:
 f=root/side/'data_info.json';info_pins[side]=checked(f,inventory['inputs/'+side+'/data_info.json']);rows=load(f);info={str(x['frame_id']):x for x in rows};assert len(info)==len(rows);infos[side]=info
inputs=load(Q/'bounded-original-source-inputs.json');assert ref(inputs['staged_database']['path'])==inputs['staged_database'];db=sqlite3.connect(Path(inputs['staged_database']['path']).as_uri()+'?mode=ro',uri=True);prediction=json.loads(db.execute('SELECT prediction FROM events WHERE ordinal=10').fetchone()[0]);mapped=[];source_sides={};info_clock_matches=0
for cid in sorted(map(int,inputs['components'])):
 for raw, in db.execute(f'SELECT raw FROM pc{cid}_observations'):
  row=json.loads(raw);node=row['node'];frame=node['frame_id'];matches=[]
  for side,info in infos.items():
   meta=info.get(frame)
   if meta is not None and meta['sequence_id']=='0080' and int(meta['pointcloud_timestamp'])==row['state_us']:matches.append((side,meta))
  assert len(matches)==1,(node['source_id'],frame,row['state_us'])
  side,meta=matches[0];source_sides.setdefault(node['source_id'],set()).add(side);clock=int(meta['image_timestamp'])==node['information_us'];info_clock_matches+=clock
  mapped.append(dict(component=cid,source_id=node['source_id'],frame_id=frame,node_id=node['node_id'],state_us=row['state_us'],information_us=node['information_us'],side=side,sequence=meta['sequence_id'],pointcloud_time_exact=True,image_information_time_exact=clock))
assert len(mapped)==261 and all(len(x)==1 for x in source_sides.values());assert info_clock_matches==261
frame=prediction['frame_id'];reference=prediction['box_reference_timestamp_us'];candidates=[]
for side,info in infos.items():
 meta=info[frame];candidates.append(dict(side=side,frame_id=frame,sequence=meta['sequence_id'],pointcloud_timestamp=int(meta['pointcloud_timestamp']),image_timestamp=int(meta['image_timestamp']),same_sequence=meta['sequence_id']=='0080',exact_output_reference_time=int(meta['pointcloud_timestamp'])==reference))
selected=[x for x in candidates if x['same_sequence'] and x['exact_output_reference_time']];assert len(selected)==1 and selected[0]['side']=='vehicle-side';assert prediction['coordinate_frame']=='world' and prediction['state_layout']=='gravity_xyz_length_width_height_yaw_vxy';db.close()
raw_inventory={x['path']:x for x in manifest['payload_inventory']};decls=[x for path,x in raw_inventory.items() if path.startswith('vehicle-side/') and path.endswith('/'+frame+'.json') and any(z in path for z in ['/label/','/calib/'])]
assert any('/label/lidar/' in x['path'] for x in decls)
r=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_posthoc_source_side_frame_and_clock_metadata_join_v1',auditor=ref(__file__),qualified_state_pair=ref(Q/'complete-selected-state-pair-readback.json'),staged_database=inputs['staged_database'],verified_original_inventory=ip,inventory_readback=ref(B/'verified-inventory/readback.json'),input_manifest=mp,side_metadata=info_pins,all261_original_observations_unique_side_sequence_and_integer_time_join=True,source_side_mapping={str(k):next(iter(v)) for k,v in source_sides.items()},all261_information_timestamps_exact_image_metadata=True,observation_joins=mapped,output_frame=dict(sequence='0080',event=10,frame_id=frame,coordinate_frame=prediction['coordinate_frame'],state_layout=prediction['state_layout'],box_reference_timestamp_us=reference,decision_timestamp_us=prediction['decision_timestamp_us']),same_named_frame_candidates=candidates,unique_exact_output_reference_side='vehicle-side',future_label_and_calibration_file_declarations_only=decls,source_labels_or_calibration_matrix_contents_opened=False,GT_objects_or_matching_or_metric_or_new_state_computation=False,archive4GB_or_full_raw106535_files_rehashed=False,no_new_runtime_GT_information_or_model_selection=True,full_F_H_I_K_A_K_accepted=False,next='Before any posthoc GT calculation, bind original vehicle-side label and calibration bytes, original world-coordinate conversion/class/ROI/time protocol and specific execution scope. Single-frame geometry alone cannot prove identity recovery quality or full online causal benefit.')
(D/'source-routing-readback.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');(P/'current-F0080-posthoc-source-path.txt').write_text(str(D)+'\n');print(json.dumps(dict(path=str(D/'source-routing-readback.json'),observations=261,mapping=r['source_side_mapping'],output_side=selected[0],label_contents_read=False)))
