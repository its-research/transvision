"""Frozen-source test-path inspection; no author code/model execution."""
import ast,datetime,hashlib,json
from pathlib import Path
B=Path('/Volumes/Data/test/recover-before-fuse')
A=B/'artifacts/rbf-CoopTrack-SparseCoop-complete-native-source-20261006T230625589928Z/CoopTrack/author-source'
fp=json.loads((B/'native-protocol-fingerprints-20261025/parser-v2/protocol-fingerprints.json').read_text());bp=next(Path(x['path']) for x in fp['source_pins'] if x['path'].endswith('/full-native-cooperative-staged-binding.json'));bind=json.loads(bp.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(bp)==next(x['sha256'] for x in fp['source_pins'] if x['path']==str(bp))
paths=['projects/configs_spd_coop/cooptrack/tiny_track_r50_stream_bs8_48epoch_3cls.py','projects/mmdet3d_plugin/cooptrack/detectors/cooptrack.py','projects/mmdet3d_plugin/datasets/pipelines/loading.py','projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py']
source={};pins=[]
for rel in paths:
 p=A/rel;pin=bind['original_author_files'][rel];assert p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256'];source[rel]=ast.parse(p.read_text());pins.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
config=source[paths[0]];assign={n.targets[0].id:n.value for n in config.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)};inf=ast.literal_eval(assign['inf_keys']);assert inf==['query_feats','query_embeds','cache_motion_feats','ref_pts','pred_boxes']
pipeline=assign['test_pipeline'];collect=[];annotations=[]
for n in ast.walk(pipeline):
 if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Name) or n.func.id!='dict':continue
 kw={x.arg:x.value for x in n.keywords};ty=kw.get('type')
 if not isinstance(ty,ast.Constant):continue
 if ty.value=='CustomCollect3D':
  for x in kw['keys'].elts:
   if isinstance(x,ast.Starred):assert isinstance(x.value,ast.Name) and x.value.id=='inf_keys';collect.extend(inf)
   else:collect.append(ast.literal_eval(x))
  meta=ast.literal_eval(kw['meta_keys'])
 if ty.value=='LoadAnnotations3D_E2E':annotations.append({k:ast.literal_eval(x) for k,x in kw.items() if k.startswith('with_')})
assert len(annotations)==1 and annotations[0]['with_future_anns'] is False
assert not any('forecast' in x or 'future' in x for x in collect+list(meta))
fr=[n for n in ast.walk(config) if isinstance(n,ast.keyword) and n.arg=='future_reasoning'];assert len(fr)==1 and ast.literal_eval(fr[0].value) is False
clazz=next(n for n in source[paths[1]].body if isinstance(n,ast.ClassDef) and n.name=='CoopTrack');funcs={n.name:n for n in clazz.body if isinstance(n,ast.FunctionDef)}
chain=['forward_test','simple_test_track','_forward_single_frame_inference'];evidence=[]
for name in chain:
 fn=funcs[name];reads=[];forward=[];gt=[]
 for n in ast.walk(fn):
  if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='kwargs':
   assert isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str);reads.append(n.slice.value)
  if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and (n.id.startswith('gt_') or 'forecasting_locs' in n.id):gt.append(n.id)
  if isinstance(n,ast.Call):
   for k in n.keywords:
    if k.arg is None and isinstance(k.value,ast.Name) and k.value.id=='kwargs':forward.append(ast.unparse(n.func))
 assert not gt
 evidence.append({'function':name,'line_start':fn.lineno,'line_end':fn.end_lineno,'direct_kwargs_reads':sorted(set(reads)),'kwargs_forwarded_to':forward,'GT_named_loads':gt})
assert evidence[0]['kwargs_forwarded_to']==['self.simple_test_track'];assert evidence[1]['kwargs_forwarded_to']==['self._forward_single_frame_inference'];assert evidence[2]['kwargs_forwarded_to']==[];assert evidence[2]['direct_kwargs_reads']==sorted(inf)
loadcls=next(n for n in source[paths[2]].body if isinstance(n,ast.ClassDef) and n.name=='LoadAnnotations3D_E2E');init=next(n for n in loadcls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__');defaults=dict(zip([x.arg for x in init.args.args][-len(init.args.defaults):],init.args.defaults));assert ast.literal_eval(defaults['with_forecasting']) is False
colcls=next(n for n in source[paths[3]].body if isinstance(n,ast.ClassDef) and n.name=='CustomCollect3D');call=next(n for n in colcls.body if isinstance(n,ast.FunctionDef) and n.name=='__call__');collection_body=ast.unparse(call)
assert 'for key in self.meta_keys:' in collection_body and 'for key in self.keys:' in collection_body and 'data[key] = results[key]' in collection_body and 'return data' in collection_body
# This intentionally does not execute an intervention or claim full information-flow verification.
report={'at':datetime.datetime.now().astimezone().isoformat(),'runtime_binding':{'path':str(bp),'sha256':sha(bp)},'source_pins':pins,'test_collected_fields':collect,'test_meta_fields':list(meta),'test_current_GT_fields_collected':[x for x in collect if x.startswith('gt_')],'future_fields_collected':[],'test_with_future_anns':False,'default_with_forecasting':False,'future_reasoning':False,'inference_entry_chain':evidence,'collector_function':{'line_start':call.lineno,'line_end':call.end_lineno,'source':collection_body},'conclusion':'Frozen test config does not collect future GT/forecast fields. Current GT boxes/labels/IDs are collected and forwarded as kwargs, but the inspected three-function inference entry chain does not read them; its terminal kwargs reads are exactly the five native INF-query fields.','scope':{'source_only':True,'GT_perturbation_dynamic_intervention_run':False,'all_transitive_module_information_flow_proven':False,'actual_infos_bytes_readback_complete':False,'native_forward_or_metrics_rerun':False,'teacher_or_models_modified':False,'full_J_complete':False}}
out=B/'native-protocol-fingerprints-20261025/test-GT-path-source-review';out.mkdir(exist_ok=False);(out/'review.json').write_text(json.dumps(report,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'review':str(out/'review.json'),'sha256':sha(out/'review.json'),'test_GT_fields':report['test_current_GT_fields_collected'],'terminal_kwargs_reads':evidence[-1]['direct_kwargs_reads'],'future_fields_collected':[]}))
