"""Read-only historical source/metadata inventory. No model, replay, or CI execution."""
import ast,collections,datetime,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
W=P.parent.parent.parent
B=Path('/Volumes/Data/test/recover-before-fuse')
ORIGINAL=B/'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z'
MANIFEST=B/'source-freezes/rbf-stage1-thirteen-run-preserved-output-archive-v1-20261002/manifest.json'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def attr(node):
 if isinstance(node,ast.Name):return node.id
 if isinstance(node,ast.Attribute):return attr(node.value)+'.'+node.attr
 return ''
def main():
 inputs=ORIGINAL/'inputs.json';plan=ORIGINAL/'streams/mechanism/first/frozen-plan.json';first=ORIGINAL/'streams/mechanism/first/M3-seed-2027/receipt.json';replay=ORIGINAL/'streams/mechanism/replay/M3-seed-2027/receipt.json'
 info=json.loads(inputs.read_bytes());assert sha(MANIFEST)==info['manifest_sha256'];manifest=json.loads(MANIFEST.read_bytes())
 for f,key in [(plan,'mechanism/first/frozen-plan.json'),(first,'mechanism/first/M3-seed-2027/receipt.json'),(replay,'mechanism/replay/M3-seed-2027/receipt.json')]:
  rec=info['original_metadata'][key];assert f.stat().st_size==rec['bytes'] and sha(f)==rec['sha256']
 frozen=json.loads(plan.read_bytes());assert frozen['cpu_threads']==1 and frozen['torch_version']=='2.9.1+cu128'
 checked=[];thread_calls=[];environment_writes=[]
 for rel,digest in frozen['current_source_hashes'].items():
  f=W/rel;assert sha(f)==digest,rel;tree=ast.parse(f.read_bytes());checked.append({'path':str(f),'sha256':digest,'bytes':f.stat().st_size})
  for node in ast.walk(tree):
   if isinstance(node,ast.Call):
    name=attr(node.func)
    if any(x in name.lower() for x in ['thread','blas','mkl','set_num','setenv','putenv']):thread_calls.append({'source':rel,'line':node.lineno,'call':ast.unparse(node)})
   if isinstance(node,(ast.Assign,ast.AugAssign)):
    targets=node.targets if isinstance(node,ast.Assign) else [node.target]
    if any('environ' in ast.unparse(target) for target in targets):environment_writes.append({'source':rel,'line':node.lineno,'statement':ast.unparse(node)})
 assert any(row['call']=='torch.set_num_threads(1)' for row in thread_calls)
 # Inspect archived names, not source host path strings (which contain "runtime").
 metadata_names=sorted(info['original_metadata']);output_names=sorted(row['member'] for row in manifest['members'])
 def runtime_name(name):
  leaf=Path(name).name.lower();return any(x in leaf for x in ['runtime','environment','threadpool','blas','launch','docker','requirements']) or leaf.endswith(('.so','.dylib','.whl'))
 candidates=[n for n in metadata_names+output_names if runtime_name(n)]
 later=ORIGINAL/'metric-original-readback-v2/mechanism/M3-seed-2027/runtime.json';metric=json.loads(later.read_bytes())
 assert set(metric)=={'adapter_source_sha256','source_trees','versions'}
 first_data=json.loads(first.read_bytes());replay_data=json.loads(replay.read_bytes());assert first_data['frames']==replay_data['frames']==3316 and first_data['sequences']==replay_data['sequences']==21
 files=[inputs,plan,first,replay,MANIFEST,later,Path(__file__)]
 result={'at':datetime.datetime.now().astimezone().isoformat(),'full_file_SHA_readback':[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in files],'all_original_source_files_bound':checked,'original_plan_cpu_threads':1,'original_plan_Torch_version':'2.9.1+cu128','thread_related_source_calls':thread_calls,'environment_writes_in_eleven_frozen_sources':environment_writes,'archived_metadata_members':len(metadata_names),'archived_output_members':len(output_names),'metadata_basename_counts':dict(collections.Counter(Path(n).name for n in metadata_names)),'output_basename_counts':dict(collections.Counter(Path(n).name for n in output_names)),'runtime_named_members_in_these_two_preserved_inventories':candidates,'later_metric_runtime_scope':'metric adapter/author-evaluator source trees and library versions; not original producer BLAS process evidence','original_M3_first_prediction_sha256':first_data['predictions_sha256'],'original_M3_replay_prediction_sha256':replay_data['predictions_sha256'],'original_M3_prediction_bytes_equal':first_data['predictions_sha256']==replay_data['predictions_sha256'],'original_producer_BLAS_thread_count_proven':False,'original_producer_loaded_BLAS_binary_SHA_proven':False,'original_launch_environment_proven':False,'root_cause_proven':False,'strict_M3_reproduction_accepted':False,'models_or_numerical_CI_executed':False,'112_contacted':False,'teacher_or_live_process_modified':False,'scope':'Only these pinned source and metadata inventories. Absence here is not global absence of historical environment evidence.'}
 out=P/'preserved-runtime-source-audit-once.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['full_file_SHA_readback','all_original_source_files_bound']}))
if __name__=='__main__':main()
