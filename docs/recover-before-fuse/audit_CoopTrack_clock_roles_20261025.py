"""Read-only source/JSON clock contract; no pickle execution or model rerun."""
import ast,datetime,hashlib,json,statistics,zipfile
from pathlib import Path
B=Path('/Volumes/Data/test/recover-before-fuse')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(4*1024**2),b''):h.update(x)
 return h.hexdigest()
def pin(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)}
pf=B/'native-protocol-fingerprints-20261025/parser-v2/protocol-fingerprints.json';prior=json.loads(pf.read_text())
bp=next(Path(x['path']) for x in prior['source_pins'] if x['path'].endswith('/full-native-cooperative-staged-binding.json'));binding=json.loads(bp.read_text());assert digest(bp)==next(x['sha256'] for x in prior['source_pins'] if x['path']==str(bp))
author=B/'artifacts/rbf-CoopTrack-SparseCoop-complete-native-source-20261006T230625589928Z/CoopTrack/author-source'
roles={};pins=[pin(bp)]
for rel in ['tools/spd_data_converter/spd_to_uniad.py','tools/spd_data_converter/spd_to_nuscenes.py','projects/mmdet3d_plugin/datasets/spd_dataset.py']:
 p=author/rel;raw=p.read_bytes();expected=binding['original_author_files'][rel];assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'];tree=ast.parse(raw);found=[]
 for node in ast.walk(tree):
  if isinstance(node,ast.Assign):
   for target in node.targets:
    if ast.unparse(target) in ["info['timestamp']","info['image_timestamp']","info['timestamp_inf']","info['image_timestamp_inf']"]:found.append({'line':node.lineno,'target':ast.unparse(target),'value':ast.unparse(node.value)})
  if isinstance(node,ast.Dict):
   for key,value in zip(node.keys,node.values):
    if isinstance(key,ast.Constant) and key.value=='timestamp' and ast.unparse(value)=="sample_info['image_timestamp']":found.append({'line':value.lineno,'evaluation_sample_timestamp':ast.unparse(value)})
  if isinstance(node,ast.keyword) and node.arg=='timestamp' and isinstance(node.value,ast.BinOp):found.append({'line':node.lineno,'loader_timestamp':ast.unparse(node.value)})
 roles[rel]=found;pins.append(pin(p))
assert any(x.get('target')=="info['timestamp']" and x['value']=="float(veh_sample_info['pointcloud_timestamp'])" for x in roles['tools/spd_data_converter/spd_to_uniad.py'])
assert any(x.get('evaluation_sample_timestamp')=="sample_info['image_timestamp']" for x in roles['tools/spd_data_converter/spd_to_nuscenes.py'])
assert any(x.get('loader_timestamp')=="info['timestamp'] / 1000000.0" for x in roles['projects/mmdet3d_plugin/datasets/spd_dataset.py'])
sample=bp.parent/'independent-full-cooperative-detection/tables/sample.json';spec=binding['metadata_files']['unpack/native-input/CoopTrack/cooperative/v1.0-trainval/sample.json'];assert digest(sample)==spec['sha256'] and sample.stat().st_size==spec['bytes'];samples=json.loads(sample.read_text());assert len(samples)==3316 and [x['token'] for x in samples]==binding['ordered_cooperative_tokens'];pins.append(pin(sample))
zp=B/'artifacts/spd-mht-k4-gt-source-recovery-20260929/V2X-Seq-SPD.zip';assert digest(zp)=='10bbf7130114e693cda8c99c6f3e0f88949b2224be9725a268cd5ee3825c97c1';pins.append(pin(zp))
with zipfile.ZipFile(zp) as z:raw=json.loads(z.read('V2X-Seq-SPD/vehicle-side/data_info.json'))
index={x['frame_id']:x for x in raw};assert len(index)==len(raw)
rows=[];offset=[];intervals={'image_us':[],'pointcloud_us':[]};lookup={x['token']:x for x in samples}
for s in samples:
 r=index[s['token']];im=int(r['image_timestamp']);pc=int(r['pointcloud_timestamp']);assert s['timestamp']==im;offset.append(im-pc)
 if s['prev']:
  prev=lookup[s['prev']];assert prev['scene_token']==s['scene_token'] and prev['next']==s['token'];r0=index[prev['token']]
  for key,field in [('image_us','image_timestamp'),('pointcloud_us','pointcloud_timestamp')]:intervals[key].append(int(r[field])-int(r0[field]))
 rows.append({'token':s['token'],'scene':s['scene_token'],'image_us':im,'pointcloud_us':pc,'image_minus_pointcloud_us':im-pc})
assert len(intervals['image_us'])==len(intervals['pointcloud_us'])==3295
stats={}
for key,values in intervals.items():stats[key]={'count':len(values),'min':min(values),'median':statistics.median(values),'max':max(values),'nonpositive':sum(x<=0 for x in values),'exact_100000us':values.count(100000),'exact_500000us':values.count(500000)}
report={'at':datetime.datetime.now().astimezone().isoformat(),'source_pins':pins,'author_source_clock_assignments':roles,'frames':len(rows),'sequences':len({x['scene'] for x in rows}),'actual_evaluation_samples_match_image_clock':True,'raw_image_minus_pointcloud_us':{'min':min(offset),'median':statistics.median(offset),'max':max(offset),'zero_count':offset.count(0)},'raw_within_scene_intervals':stats,'scope':{'model_clock_source_contract':'cooperative vehicle pointcloud_timestamp, microseconds; loader converts to seconds','evaluation_clock_actual_values':'vehicle image_timestamp, microseconds','actual_model_infos_bytes_recovered':False,'actual_model_infos_timestamp_values_newly_verified':False,'raw_pointcloud_profile_is_not_a_direct_infos_readback':True,'nominal_10Hz_not_replaced_by_reciprocal_median':True,'metric_seconds_per_frame_not_sampling_frequency':True,'source_code_or_predictions_modified':False,'official_metrics_recomputed':False,'full_J_complete':False}}
out=B/'native-protocol-fingerprints-20261025/clock-role-contract';out.mkdir(exist_ok=False)
(out/'per-frame-clock-pairs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));report['per_frame_pairs']=pin(out/'per-frame-clock-pairs.jsonl');(out/'review.json').write_text(json.dumps(report,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'report':str(out/'review.json'),'sha256':digest(out/'review.json'),'intervals':stats,'offsets':report['raw_image_minus_pointcloud_us']}))
