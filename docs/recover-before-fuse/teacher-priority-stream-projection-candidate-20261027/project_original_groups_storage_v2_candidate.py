"""Scoped data projection control from the frozen exporter AST. No training or admission bypass."""
import argparse,ast,copy,datetime,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
B=Path('/Volumes/Data/test/recover-before-fuse')
C=B/'source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source'
EXPORTER=C/'tools/event_track_v2x/train_exclusive_paper_priority.py'
TRAINER=C/'transvision/models/event_track_v2x/exclusive_allocation_training.py'
EXPORTER_SHA='103f6afb092ff897f0c614fc876e9261c25185ea295a8a0515153db0e58b2c3e'
TRAINER_SHA='e61f2803d3e50e85c409659821e3395a38f2c7aadae8d831efb377b335610adf'
FEATURES=('loss_weight','eta_upper','conditional_risk','optimization_gap','model_regret_upper','active_entropy','top_two_log_gap','log_nodes','log_loss_nodes','log_active','log_frontier','frontier_min_depth_fraction','frontier_max_depth_fraction','remaining_budget_fraction','proposal_operation','log_operation_steps','log_prefix_nodes','weighted_eta')
RECIPE='causal-component-search-state-priority-v1'
TARGET='signed_weighted_model_decision_bound_reduction_per_charged_step_v1'
WITNESS_RECIPE='exclusive_raw_search_before_after_probe_witness_v1'
INITIAL_RECIPE='exclusive_all_live_initial_search_and_catalog_v1'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def decode_qualified_storage_header(raw):
    audit=json.loads(raw)
    if audit.get('kind')!='persistent_exclusive_completion_teacher_shared_probe_witness_v2' or audit.get('raw_probe_witness_storage')!='canonical_json_shared_list_chunks_v2':
        raise ValueError('only the source-bound shared-witness-v2 representation is supported')
    # Header transport only: input bytes/DB identity and previously independently verified witness provenance are mandatory caller gates. No feature, target, candidate order or witness field is changed.
    return dict(audit,kind='persistent_exclusive_completion_teacher_raw_probe_witness_v1')

def require_preserved_prefix(audit,audit_sha):
    root=B/'teacher-hotpath-candidate-v2-20261022/readback'
    manifest=root/'result-evidence-manifest.json'
    assert sha(manifest)=='4da48702aa12c27b58f3b619ce5e9a25bdeca17b987b78d9804a503f362c60e7'
    records={r['path']:r for r in json.loads(manifest.read_bytes())['files']}
    matched=[side for side in ['original','candidate'] if audit==root/('results/'+side+'/audit.jsonl')]
    assert len(matched)==1 and audit_sha==records['results/'+matched[0]+'/audit.jsonl']['sha256']
    for name in ['results/'+matched[0]+'/audit.jsonl','results/'+matched[0]+'/sequence-0.sqlite','results/independent-targets.json','results/comparison.json']:
        row=records[name];path=root/name
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
    proof=json.loads((root/'results/independent-targets.json').read_bytes())
    assert proof['independent_target_recomputation_passed'] and proof['independent_trajectory_passed']
    numeric=proof['results']['candidate']['result']['numeric']
    assert numeric['events']==8 and numeric['labels']==26049 and numeric['atol']==numeric['rtol']==1e-8
    assert numeric['database_sha256']==records['results/candidate/sequence-0.sqlite']['sha256']
    return {'representation':'source-bound shared-witness-v2 header transport','preserved_evidence_manifest_sha256':sha(manifest),'independent_prefix_report_sha256':records['results/independent-targets.json']['sha256'],'physical_input_database_sha256':records['results/'+matched[0]+'/sequence-0.sqlite']['sha256'],'numeric_oracle_not_repeated':True,'full46_or_training_admission':False}

def build(mode):
 assert sha(EXPORTER)==EXPORTER_SHA and sha(TRAINER)==TRAINER_SHA
 fn=next(n for n in ast.parse(EXPORTER.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='export')
 loops=[n for n in fn.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='line'];assert len(loops)==1
 legacy_original=loops[0];original=copy.deepcopy(legacy_original)
 assignments=[n for n in original.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='audit']
 assert len(assignments)==1
 assignments[0].value=ast.Call(func=ast.Name(id='decode_qualified_storage_header',ctx=ast.Load()),args=[ast.Name(id='line',ctx=ast.Load())],keywords=[])
 loop=copy.deepcopy(original)
 changes=[]
 if mode=='stream':
  loop.iter=ast.Name(id='stream',ctx=ast.Load())
  class StreamGroups(ast.NodeTransformer):
   def visit_Expr(self,node):
    call=node.value
    if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='append' and isinstance(call.func.value,ast.Subscript) and isinstance(call.func.value.value,ast.Name) and call.func.value.value.id=='groups':
     assert len(call.args)==1 and not call.keywords
     changes.append(ast.dump(node,include_attributes=False))
     return ast.copy_location(ast.Expr(value=ast.Yield(value=ast.Tuple(elts=[ast.Name(id='scene',ctx=ast.Load()),call.args[0]],ctx=ast.Load()))),node)
    return self.generic_visit(node)
  loop=StreamGroups().visit(loop);assert len(changes)==1
  # Reverse the two transformations and require exact AST equality, so every original validation is retained.
  restored=copy.deepcopy(loop);restored.iter=copy.deepcopy(original.iter)
  class Restore(ast.NodeTransformer):
   def visit_Expr(self,node):
    if isinstance(node.value,ast.Yield):
     value=node.value.value;assert isinstance(value,ast.Tuple) and len(value.elts)==2
     return ast.copy_location(ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Subscript(value=ast.Name(id='groups',ctx=ast.Load()),slice=ast.Name(id='scene',ctx=ast.Load()),ctx=ast.Load()),attr='append',ctx=ast.Load()),args=[value.elts[1]],keywords=[])),node)
    return self.generic_visit(node)
  restored=Restore().visit(restored);assert ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
 init=ast.parse('root=path.parent\ngroups={}\nframes=0\nseen_events=set()\nordered_events=[]\nprediction_hashes=[]\ningestions=[]\n').body
 if mode=='stream':body=init+[ast.With(items=[ast.withitem(context_expr=ast.Call(func=ast.Attribute(value=ast.Name(id='path',ctx=ast.Load()),attr='open',ctx=ast.Load()),args=[ast.Constant(value='rb')],keywords=[]),optional_vars=ast.Name(id='stream',ctx=ast.Store()))],body=[loop])]
 else:body=init+[loop,ast.Return(value=ast.Name(id='groups',ctx=ast.Load()))]
 generated=ast.FunctionDef(name='project',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='path')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body,decorator_list=[])
 validate=next(n for n in ast.parse(TRAINER.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='_validate_group')
 tree=ast.fix_missing_locations(ast.Module(body=[validate,generated],type_ignores=[]));namespace=dict(np=np,FEATURES=FEATURES,RECIPE=RECIPE,TARGET=TARGET,WITNESS_RECIPE=WITNESS_RECIPE,INITIAL_RECIPE=INITIAL_RECIPE,json=json,decode_qualified_storage_header=decode_qualified_storage_header)
 exec(compile(tree,str(EXPORTER)+'#projection-control','exec'),namespace)
 return namespace['project'],hashlib.sha256(ast.dump(original,include_attributes=False).encode()).hexdigest(),hashlib.sha256(ast.dump(generated,include_attributes=False).encode()).hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mode',choices=['materialized','stream'],required=True);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--audit-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not sys.flags.optimize and sys.platform=='darwin'
 assert a.audit.is_absolute() and sha(a.audit)==a.audit_sha256 and a.output.is_absolute() and not a.output.exists()
 storage_binding=require_preserved_prefix(a.audit,a.audit_sha256)
 with a.audit.open('rb') as stream:actual_events=sum(1 for line in stream)
 assert actual_events==8,'this control is bound to the preserved eight-event prefix only'
 function,original_ast,generated_ast=build(a.mode);a.output.mkdir(parents=True,exist_ok=False)
 started=time.monotonic();cpu=time.process_time();streams={};counts={}
 try:
  if a.mode=='materialized':
   groups=function(a.audit);records=((scene,row) for scene in sorted(groups) for row in groups[scene])
  else:records=function(a.audit)
  for scene,row in records:
   assert isinstance(scene,str) and scene.isdigit() and len(scene)==4
   if scene not in streams:
    streams[scene]=(a.output/(scene+'.jsonl')).open('xb');counts[scene]={'groups':0,'labels':0}
   streams[scene].write(canonical(row)+b'\n');counts[scene]['groups']+=1;counts[scene]['labels']+=len(row['targets'])
 finally:
  for stream in streams.values():stream.close()
 elapsed=time.monotonic()-started;cpu_used=time.process_time()-cpu
 assert sha(a.audit)==a.audit_sha256 and sha(EXPORTER)==EXPORTER_SHA and sha(TRAINER)==TRAINER_SHA
 files=[{'sequence_id':scene,'path':str(a.output/(scene+'.jsonl')),'bytes':(a.output/(scene+'.jsonl')).stat().st_size,'sha256':sha(a.output/(scene+'.jsonl')),'groups':counts[scene]['groups'],'labels':counts[scene]['labels']} for scene in sorted(counts)]
 report={'at':datetime.datetime.now().astimezone().isoformat(),'mode':a.mode,'audit':str(a.audit),'audit_sha256':a.audit_sha256,'exporter_sha256':EXPORTER_SHA,'trainer_sha256':TRAINER_SHA,'projection_control_entry_sha256':sha(__file__),'original_export_group_loop_AST_sha256':original_ast,'generated_projection_AST_sha256':generated_ast,'all_original_per_event_and_group_assertions_preserved':True,'files':files,'events_in_scope':actual_events,'storage_representation_binding':storage_binding,'groups':sum(v['groups'] for v in counts.values()),'labels':sum(v['labels'] for v in counts.values()),'wall_seconds':elapsed,'CPU_seconds':cpu_used,'process_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_RSS_unit':'bytes on macOS; process lifetime includes imports','numeric_teacher_oracle_rerun':False,'training_started':False,'all_admission_and_source_gates_still_required':True,'full46_teacher_accepted':False,'priority_training_admitted':False,'formal_isolated_resource_measurement':False}
 (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'mode':a.mode,'groups':report['groups'],'labels':report['labels'],'wall_seconds':elapsed,'peak_RSS_bytes':report['process_peak_RSS_bytes']}))
if __name__=='__main__':main()
