"""Static intraclass reachability of frozen native inference modules."""
import ast,datetime,hashlib,json
from pathlib import Path
B=Path('/Volumes/Data/test/recover-before-fuse');A=B/'artifacts/rbf-CoopTrack-SparseCoop-complete-native-source-20261006T230625589928Z/CoopTrack/author-source'
prev=B/'native-protocol-fingerprints-20261025/test-GT-path-source-review/review.json';base=json.loads(prev.read_text());bp=Path(base['runtime_binding']['path']);assert hashlib.sha256(bp.read_bytes()).hexdigest()==base['runtime_binding']['sha256'];bind=json.loads(bp.read_text())
modules=[('spatial_temporal_reason.py','SpatialTemporalReasoner'),('motion_extractor.py','MotionExtractor'),('latent_transformation.py','LatentTransformation')];result=[];pins=[]
for filename,classname in modules:
 rel='projects/mmdet3d_plugin/cooptrack/modules/'+filename;p=A/rel;raw=p.read_bytes();spec=bind['original_author_files'][rel];assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256'];pins.append({'path':str(p),'sha256':spec['sha256'],'bytes':len(raw)})
 tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==classname);funcs={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
 edges={};calls={};io={};gt={};sample={}
 for name,fn in funcs.items():
  allcalls=[ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n,ast.Call)]
  edges[name]=sorted({x[5:] for x in allcalls if x.startswith('self.') and x[5:] in funcs})
  calls[name]=sorted(set(allcalls));io[name]=sorted({x for x in allcalls if x in ['open','eval','exec','__import__'] or x.endswith(('.load','.loads','.read_text','.read_bytes','.open','.imread','.read_pickle'))})
  gt[name]=sorted({n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id.startswith('gt_')})
  sample[name]=sum(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id=='sample_idx' for n in ast.walk(fn))
 seen=set();queue=['forward']
 while queue:
  name=queue.pop()
  if name in seen:continue
  seen.add(name);queue.extend(edges[name])
 assert not any(io[x] for x in seen)
 assert not any(gt[x] for x in seen)
 if classname=='SpatialTemporalReasoner':assert '_gen_asso_label' in funcs and '_gen_asso_label' not in seen
 result.append({'class':classname,'reachable_from_forward':sorted(seen),'intraclass_edges':{x:edges[x] for x in sorted(seen)},'calls_in_reachable_methods':{x:calls[x] for x in sorted(seen)},'direct_io_calls_in_reachable_methods':{x:io[x] for x in sorted(seen)},'GT_named_reads_in_reachable_methods':{x:gt[x] for x in sorted(seen)},'sample_idx_load_counts':{x:sample[x] for x in sorted(seen)},'GT_label_generator_reachable':('_gen_asso_label' in seen) if '_gen_asso_label' in funcs else None,'scope':'Syntactic intraclass closure, including both conditional branches; constructor and external library/submodule internals are not proven by this scan.'})
report={'at':datetime.datetime.now().astimezone().isoformat(),'runtime_binding':base['runtime_binding'],'prior_entry_review':{'path':str(prev),'sha256':hashlib.sha256(prev.read_bytes()).hexdigest()},'source_pins':pins,'modules':result,'conclusion':'For these three exact frozen author modules, syntactic forward intraclass closures contain no direct file load or GT-named argument reads. The reasoner association-label generator is outside its forward closure; motion features are derived from cached predicted boxes. This extends the entry-path source review without claiming dynamic intervention or whole-program causality.','scope':{'author_code_executed':False,'model_or_teacher_modified':False,'dynamic_GT_intervention_run':False,'whole_program_information_flow_proven':False,'actual_infos_bytes_readback_complete':False,'full_J_complete':False}}
out=B/'native-protocol-fingerprints-20261025/reasoner-static-reachability';out.mkdir(exist_ok=False);(out/'review.json').write_text(json.dumps(report,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'path':str(out/'review.json'),'sha256':hashlib.sha256((out/'review.json').read_bytes()).hexdigest(),'modules':[{'class':x['class'],'reachable_methods':len(x['reachable_from_forward']),'GT_label_generator_reachable':x['GT_label_generator_reachable']} for x in result]}))
