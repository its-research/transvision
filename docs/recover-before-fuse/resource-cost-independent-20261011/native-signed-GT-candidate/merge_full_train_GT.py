"""Full train evaluator union, preserving parent streams and oracle evidence."""
from __future__ import annotations
from collections import Counter
import hashlib,json
from pathlib import Path
import sys
ROOT=Path('/Users/lbin/transvision');HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(HERE)]
from verify_full_train_GT_union import verify,NEW_RECIPE
from transvision.models.event_track_v2x import v2v4real_ground_truth as gt
from transvision.models.event_track_v2x.detection_cache_v2 import canonical
from transvision.models.event_track_v2x.paper_evaluation_policy import native_vehicle

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def merge(parts,mapping,mapping_sha,coverage_path,coverage_sha,reuse_path,reuse_sha,output):
 if digest(coverage_path)!=coverage_sha or digest(reuse_path)!=reuse_sha:raise ValueError('coverage or reuse evidence SHA differs')
 coverage=json.loads(Path(coverage_path).read_bytes());reuse=json.loads(Path(reuse_path).read_bytes());expected={p['receipt_sha256'] for p in coverage['parts']}
 if len(expected)!=8 or coverage['paired_frames']!=7105 or coverage['sequences']!=32:raise ValueError('original full train coverage required')
 qualification=verify(parts,mapping,mapping_sha);frames=[];audits=[];manifests=[];seen=set();classes=Counter()
 for part in parts:
  root=Path(part['path']).resolve();m=json.loads((root/'manifest.json').read_bytes());seen.add(m['volume_receipt_sha256'])
  stable=('kind','split','class_scope','evaluation_class','evaluation_protocol','native_label_source','time_basis','coordinate_frame','box_representation','gt_range','source_local_roi','final_ego_roi','deduplication','identity_rule','reference_commit','reference_scope','reference_source_sha256','oracle_corner_atol_m')
  if manifests and any(m.get(k)!=manifests[0].get(k) for k in stable):raise ValueError('parent protocol definitions differ')
  if m['recipe']==gt.VEHICLE_GT_RECIPE:
   if not any(x['part']==root.name and x.get('every_annotation_dataclass_exact_equal') is True for x in reuse['parts']):raise ValueError('original positive-domain parser reuse unproven')
  for source,sha in m['source_sha256'].items():
   if digest(ROOT/source)!=sha:raise ValueError('parent source SHA changed')
  fs=[json.loads(l) for l in (root/'frames.jsonl').read_bytes().splitlines()];a=[json.loads(l) for l in (root/'audit.jsonl').read_bytes().splitlines()]
  for f,row in zip(fs,a):
   row=dict(row,parent_oracle_binding={'part_manifest_sha256':part['manifest_sha256'],'frame_sha256':hashlib.sha256(canonical(f)).hexdigest(),'audit_sha256':hashlib.sha256(canonical(row)).hexdigest()})
   frames.append(f);audits.append(row)
   for v in row['raw_classes_by_source'].values():classes.update(v)
  manifests.append(m)
 if seen!=expected:raise ValueError('original volume set differs')
 ordered=sorted(zip(frames,audits),key=lambda x:(x[0]['sequence_id'],x[0]['frame_ordinal']));frames,audits=zip(*ordered);counts=Counter(f['sequence_id'] for f in frames);egos={f['sequence_id']:f['ego_cav'] for f in frames}
 streams={name:b''.join(canonical(x)+b'\n' for x in rows) for name,rows in [('frames.jsonl',frames),('audit.jsonl',audits)]};m=dict(manifests[0]);m.update(recipe=NEW_RECIPE,paired_frames=len(frames),source_frames=2*len(frames),sequence_frames=dict(counts),ego_agents=egos,gt_objects=sum(len(f['objects']) for f in frames),raw_annotation_counts=dict(classes),oracle_compared_frames=len(frames),oracle_max_abs_corner_error_m=max(x['oracle_max_abs_corner_error_m'] for x in manifests),part_bindings=qualification['parts'],full_official_split_verified=True,formal_mapping_sha256=mapping_sha,positive_domain_reuse_receipt_sha256=reuse_sha,original_volume_coverage_sha256=coverage_sha,source_sha256={str(Path(__file__).resolve().relative_to(ROOT)):digest(__file__),str((HERE/'verify_full_train_GT_union.py').relative_to(ROOT)):digest(HERE/'verify_full_train_GT_union.py')},volume_receipt_sha256=hashlib.sha256(canonical(sorted(expected))).hexdigest(),paper_eligible=False,local_track_count=None,local_tracks_with_multiple_mapped_ids=None)
 m.update(ego_agents_sha256=hashlib.sha256(canonical(egos)).hexdigest(),ego_agents_hash_encoding='canonical merged mapping',selected_native_annotation_counts={k:v for k,v in classes.items() if native_vehicle(k)},excluded_native_annotation_counts={k:v for k,v in classes.items() if not native_vehicle(k)},raw_count_unit='per_source_frame_annotation_in_full_official_train',runtime_by_part=[{'part':x['path'],'runtime':v['runtime']} for x,v in zip(parts,manifests)])
 for name,data in streams.items():m[name.split('.')[0]+'_sha256']=hashlib.sha256(data).hexdigest()
 verify(parts,mapping,mapping_sha)
 output=Path(output).resolve()
 if output.exists():raise ValueError('fresh union output required')
 output.mkdir()
 for name,data in [*streams.items(),('manifest.json',canonical(m))]:
  with (output/name).open('xb') as f:f.write(data)
 old=gt.VEHICLE_GT_RECIPE
 try:
  gt.VEHICLE_GT_RECIPE=NEW_RECIPE;loaded,reread=gt.load_vehicle_ground_truth(output,expected_manifest_sha256=digest(output/'manifest.json'))
 finally:gt.VEHICLE_GT_RECIPE=old
 if loaded!=m or tuple(reread)!=tuple(frames):raise ValueError('full union readback differs')
 return m
