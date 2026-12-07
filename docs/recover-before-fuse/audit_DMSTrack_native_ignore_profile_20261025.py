"""Inspect fixed native filter rules and all staged inputs; no metric rerun."""
from pathlib import Path
import ast,collections,datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse');D=B/'local-workspace/transvision/docs/recover-before-fuse';f=json.loads((B/'native-protocol-fingerprints-20261025/parser-v2/protocol-fingerprints.json').read_text());rp=next(Path(x['path']) for x in f['source_pins'] if x['path'].endswith('/source-locked-author-evaluation/report.json'));assert hashlib.sha256(rp.read_bytes()).hexdigest()==next(x['sha256'] for x in f['source_pins'] if x['path']==str(rp));report=json.loads(rp.read_text());source=B/'artifacts/rbf-public-author-native-asset-acquisition-20261006T214405929601Z/native-source/DMSTrack'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
pins=[pin(rp)]
for name,pinsha in report['source']['files'].items():p=source/name;assert sha(p)==pinsha;pins.append(pin(p))
wp=B/'source-freezes/rbf-public-author-native-asset-acquisition-20261006T214405929601Z/evaluate_original_DMSTrack_native_with_original_sum_semantics_20261007T053814574939Z.py';assert sha(wp)==report['wrapper_sha256'];pins.append(pin(wp));wrapper=ast.parse(wp.read_text());backend=next(x for x in wrapper.body if isinstance(x,ast.FunctionDef) and x.name=='backend');call=next(x for x in ast.walk(backend) if isinstance(x,ast.Call) and ast.unparse(x.func)=='native.evaluate');assert [ast.literal_eval(x) for x in call.args[2:]]==[1,True,False,0.25]; assert {x.arg:ast.literal_eval(x.value) for x in call.keywords}=={'evaluate_v2v4real':True,'seq_eval_mode':'all','v2v4real_split':'val'}
ev=source/'AB3DMOT/scripts/KITTI/evaluate.py';tree=ast.parse(ev.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='trackingEvaluation');funcs={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)};init=funcs['__init__'];defs=dict(zip([a.arg for a in init.args.args][-len(init.args.defaults):],init.args.defaults));thresholds={k:ast.literal_eval(defs[k]) for k in ['max_truncation','min_height','max_occlusion']};assert thresholds=={'max_truncation':0,'min_height':25,'max_occlusion':2}
evaluate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate');ctor=next(n for n in ast.walk(evaluate) if isinstance(n,ast.Call) and ast.unparse(n.func)=='trackingEvaluation');assert not set(thresholds)&{k.arg for k in ctor.keywords}
rules=[]
for fn in funcs.values():
 for node in ast.walk(fn):
  if isinstance(node,ast.If):
   expr=ast.unparse(node.test)
   if ('tt_height' in expr and 'self.min_height' in expr) or ('gg.occlusion' in expr and 'self.max_occlusion' in expr) or ('overlap > 0.5' in expr and 'tt.valid' in expr):rules.append({'function':fn.name,'line':node.lineno,'predicate':expr})
assert any('tt_height <= self.min_height' in x['predicate'] and 'not tt.valid' in x['predicate'] for x in rules)
summary={};inputs=[]
for path,digest in report['input_sha256'].items():
 p=Path(path);assert sha(p)==digest;inputs.append(pin(p))
 if p.name not in ['predictions.jsonl','ground_truth.jsonl']:continue
 rows=[json.loads(x) for x in p.read_text().splitlines()];identities=[(x['sequence_id'],x['frame_index']) for x in rows];assert len(identities)==len(set(identities))==1993
 counter=collections.Counter();heights=[];objects=0
 for row in rows:
  for obj in row['objects']:
   objects+=1;box=obj['bbox_2d'];assert len(box)==4;height=abs(box[1]-box[3]);heights.append(height);counter[obj['class_label']]+=1
 summary[p.name]={'frames':len(rows),'sequences':len({x['sequence_id'] for x in rows}),'objects':objects,'classes':dict(counter),'zero_2D_height_objects':heights.count(0),'2D_height_at_most25_objects':sum(x<=25 for x in heights),'maximum_2D_height':max(heights)}
assert summary['predictions.jsonl']['objects']==42769 and summary['ground_truth.jsonl']['objects']==31419
staged=[];gtattrs=collections.Counter();textcounts={'predictions':0,'ground_truth':0}
for rel,digest in report['artifacts'].items():
 if not (rel.startswith('AB3DMOT/results/v2v4real/rbf_vehicle/data_0/') or rel.startswith('AB3DMOT/scripts/KITTI/v2v4real_val_label/')):continue
 p=rp.parent/rel;assert sha(p)==digest;staged.append(pin(p));gt='/v2v4real_val_label/' in '/'+rel
 for line in p.read_text().splitlines():
  if not line.strip():continue
  a=line.split();assert len(a)>=17;textcounts['ground_truth' if gt else 'predictions']+=1
  assert a[2].lower()=='car';assert abs(float(a[7])-float(a[9]))==0
  if gt:gtattrs[(float(a[3]),int(a[4]))]+=1
assert textcounts=={'predictions':42769,'ground_truth':31419} and len(staged)==18
out=B/'native-protocol-fingerprints-20261025/DMSTrack-native-ignore-profile';out.mkdir(exist_ok=False)
r={'at':datetime.datetime.now().astimezone().isoformat(),'source_and_runtime_wrapper_pins':pins,'actual_metric_input_pins':inputs,'all18_staged_KITTI_inputs_pins':staged,'actual_native_protocol':report['protocol'],'unchanged_constructor_defaults':thresholds,'actual_wrapper_native_evaluate_positional_arguments_after_mail':[ast.literal_eval(x) for x in call.args[2:]],'actual_wrapper_native_evaluate_keyword_arguments':{x.arg:ast.literal_eval(x.value) for x in call.keywords},'native_ignore_predicates':rules,'all_native_JSONL_input_profiles':summary,'all_staged_KITTI_text_row_counts':textcounts,'GT_truncation_occlusion_counts':[{'truncation':k[0],'occlusion':k[1],'objects':v} for k,v in sorted(gtattrs.items())],'interpretation':'All42769 actual native prediction objects have zero 2D height. If unmatched at a given operating threshold they meet the unchanged native height-ignore predicate, even with3D IoU matching. This is a protocol caveat, not a new matching/FP calculation or evidence of common protocol equivalence.','scope':{'no_SPD_50m_ROI_inferred':True,'upstream_detection_or_GT_spatial_ROI_not_proven_by_this_backend_rule_review':True,'model_or_metric_engine_rerun':False,'numeric_results_modified':False,'native_ignored_unmatched_rule_modified':False,'formal_same_resource_qualified':False,'whole_J_complete':False,'teacher_modified':False}}
(out/'review.json').write_text(json.dumps(r,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'report':str(out/'review.json'),'sha256':sha(out/'review.json'),'profiles':summary,'GT_attributes':r['GT_truncation_occlusion_counts'],'metric_engine_rerun':False}))
