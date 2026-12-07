"""Linux-only frozen full-target/trajectory/factor verification for one sequence.
Mixed-producer input binding replaces the historical single-producer collector,
not the mathematical oracles. Full 46-sequence transport remains prerequisite.
"""
from pathlib import Path,PurePosixPath
import argparse,datetime,hashlib,importlib.util,json,os,shutil,sys,tarfile,time
from validate_mixed_teacher_receipt import validate as validate_coverage,OLD,NEW
from validate_mixed_native_provenance import validate as validate_native
PACKAGE_SHA='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
ORIGINAL_ENTRY_SHA='09fe0ce2964b578cc502161ad6e06ed1a12a1295e69ebd9c6e953cec4bf7c362'
ENTRY_SHA='a92fcc7876a8b304b61f3fb0520a2d0bdca58c67fde3409b5c3ad0c874de9f9a'
ORIGINAL_MANIFEST_SHA='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'
READER_SHA='42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'
JUMPS_SHA='ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'
JUMPS_SCOPE_SHA='8d60af6f26d864777f7c7b0841200f249ec3e05ace7f3afbc4b7438c4ad731c3'
P=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def read_manifest(path,digest):
 assert sha(path)==digest;data=json.loads(path.read_bytes())
 assert sha(P/'original-input-manifest.json')==ORIGINAL_MANIFEST_SHA
 original=json.loads((P/'original-input-manifest.json').read_bytes())
 assert {k:v for k,v in data.items() if k not in ('verification_source_chain','driver_pins')}=={k:v for k,v in original.items() if k!='driver_pins'}
 chain=data['verification_source_chain'];assert chain['kind']=='explicit_payload_cache_and_jumps_once_verification_overlay_v1'
 assert chain['original_manifest_sha256']==ORIGINAL_MANIFEST_SHA
 assert chain['original_entry_sha256']==ORIGINAL_ENTRY_SHA and chain['candidate_entry_sha256']==ENTRY_SHA
 assert chain['original_reader_sha256']=='5926f1bcd4a2b493040cf0cbc2054be15a77efce560c7f10e67360f4c09616b7' and chain['candidate_reader_sha256']==READER_SHA
 assert set(chain['source_files'])=={'verification-entry.py','verification-reader.py','run_mixed_teacher_numeric.py','join_mixed_teacher_numeric.py','jumps_once.py','teacher_jumps_scope.py'}
 assert chain['predecessor_manifest_sha256']=='af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'
 assert chain['predecessor_entry_sha256']=='65b287225b98fa0b9f6442d8359778630669a444a631315b9c015e028c6e8d75'
 assert chain['source_files']['jumps_once.py']==JUMPS_SHA and chain['source_files']['teacher_jumps_scope.py']==JUMPS_SCOPE_SHA
 for name,pin in chain['source_files'].items():assert sha(P/name)==pin
 effective=dict(original['source_bindings']['frozen_runtime_files'])
 effective['runtime/verify_portable_sequence_targets_candidate.py']=ENTRY_SHA
 effective['runtime/independent-storage-v2/compact_teacher_live_reader.py']=READER_SHA
 effective['runtime/jumps_once.py']=JUMPS_SHA
 effective['runtime/teacher_jumps_scope.py']=JUMPS_SCOPE_SHA
 assert chain['effective_runtime_files']==effective
 assert chain['source_files']['verification-entry.py']==ENTRY_SHA and chain['source_files']['verification-reader.py']==READER_SHA
 assert {k:v for k,v in data['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in original['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
 assert data['kind']=='complete_mixed_teacher_numeric_inputs_v2' and data['collection_task']==NEW and data['old_source_task']==OLD
 assert data['complete_transport_and_serialization_coverage'] is True
 expectations=data['source_expectation_sha256_by_producer'];assert set(expectations)=={OLD,NEW}
 assert expectations[OLD]=='a24c112dd1bf8b9a0b6aaf6f6126c7b3038a245bc44e7ae7bef4a87609bf3e6f'
 assert expectations[NEW]=='d240a22710bf6e5e0bad654b1fd29a1d2f9a90bcc5739d1bd7feaa09874756b7'
 assert data['independent_target_arithmetic_accepted'] is False and data['priority_training_admitted'] is False
 assert set(data['driver_pins'])=={'validate_mixed_teacher_receipt.py','validate_mixed_native_provenance.py','run_mixed_teacher_numeric.py','prepare_mixed_numeric_manifest.py'}
 for name,pin in data['driver_pins'].items():assert Path(name).name==name and sha(P/name)==pin
 coverage=validate_coverage(data['receipt'],data['release'],data['events'],data['registered'])
 actual={r['sequence_id']:r for r in data['rows']};assert len(actual)==len(data['rows'])==46
 for r in coverage['rows']:
  row=actual[r['sequence_id']]
  assert all(row[k]==v for k,v in r.items())
  assert row['storage']['task_id']==row['source_task'] and row['storage']['sequence_id']==row['sequence_id']
  assert row['storage']==next(x for x in data['receipt']['sequence_storage'] if x['sequence_id']==row['sequence_id'])
 dynamic={'admitted_GPU_UUIDs','cache_relative_root','storage_task_id','handover_reused'}
 assert {k:v for k,v in data['receipt']['plan'].items() if k not in dynamic}=={k:v for k,v in data['published_plan'].items() if k not in dynamic}
 return data

def stage_frozen_runtime(package,root,bindings,source_task):
 assert sha(package)==PACKAGE_SHA and source_task in (OLD,NEW) and not root.exists()
 root.mkdir();expected=bindings['frozen_runtime_files'];seen=set()
 with tarfile.open(package,'r|gz') as tar:
  for member in tar:
   if not member.isfile() or not member.name.startswith('runtime/'):continue
   assert member.name in expected and member.name not in seen
   relative=PurePosixPath(member.name).relative_to('runtime');assert '..' not in relative.parts
   raw=tar.extractfile(member).read();assert hashlib.sha256(raw).hexdigest()==expected[member.name];seen.add(member.name)
   dest=root/str(relative);dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('xb') as f:f.write(raw)
 assert seen==set(expected) and sha(root/'verify_portable_sequence_targets_candidate.py')==ORIGINAL_ENTRY_SHA
 # The original archive has been verified in full before the explicit verifier-only overlay.
 assert sha(root/'independent-storage-v2/compact_teacher_live_reader.py')=='5926f1bcd4a2b493040cf0cbc2054be15a77efce560c7f10e67360f4c09616b7'
 assert sha(P/'verification-entry.py')==ENTRY_SHA and sha(P/'verification-reader.py')==READER_SHA
 (root/'verify_portable_sequence_targets_candidate.py').write_bytes((P/'verification-entry.py').read_bytes())
 (root/'independent-storage-v2/compact_teacher_live_reader.py').write_bytes((P/'verification-reader.py').read_bytes())
 assert sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA and sha(root/'independent-storage-v2/compact_teacher_live_reader.py')==READER_SHA
 for name,digest in [('jumps_once.py',JUMPS_SHA),('teacher_jumps_scope.py',JUMPS_SCOPE_SHA)]:
  assert sha(P/name)==digest
  with (root/name).open('xb') as f:f.write((P/name).read_bytes())
  assert sha(root/name)==digest
 path=root/'runtime-source-expectation.json';old=json.loads(path.read_bytes())
 assert old['expected_runtime_sources']==bindings['expected_runtime_sources_by_producer'][OLD]
 modified=dict(old,expected_runtime_sources=bindings['expected_runtime_sources_by_producer'][source_task])
 if source_task==NEW:
  assert {k for k in old['expected_runtime_sources'] if old['expected_runtime_sources'][k]!=modified['expected_runtime_sources'][k]}==set(bindings['changed_sources'])
  path.write_text(json.dumps(modified,indent=2)+'\n')
 return sha(path)

def load_entry(root,expectation_sha):
 assert sha(root/'verify_portable_sequence_targets_candidate.py')==ENTRY_SHA
 # Only the source-expectation digest and root follow the explicit producer map.
 # Frozen numeric functions, constants and six oracle files stay byte-identical.
 sys.path.insert(0,str(root));spec=importlib.util.spec_from_file_location('frozen_mixed_teacher_entry',root/'verify_portable_sequence_targets_candidate.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
 entry.ROOT=root;entry.SOURCE_EXPECTATION_SHA=expectation_sha
 for name,pin in entry.PINS.items():assert sha(root/'independent-storage-v2'/name)==pin
 return entry

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--manifest-sha256',required=True);ap.add_argument('--sequence',required=True);ap.add_argument('--runtime-package',type=Path,required=True);ap.add_argument('--reference-bundle',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resource-admission',type=Path,required=True);ap.add_argument('--resource-admission-sha256',required=True);ap.add_argument('--archive-root',type=Path);a=ap.parse_args()
 assert not sys.flags.optimize and sys.platform=='linux','Numerical execution requires an independently admitted Linux environment'
 for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):assert os.environ.get(key)=='1'
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('NVIDIA_VISIBLE_DEVICES')=='void'
 assert sha(a.resource_admission)==a.resource_admission_sha256;admission=json.loads(a.resource_admission.read_bytes());assert admission['purpose']=='independent_teacher_numeric' and admission['resource_admission_passed'] is True
 assert admission['input_manifest_sha256']==a.manifest_sha256 and admission['CUDA_disabled'] is True
 assert set(admission['CPU_affinity'])==set(os.sched_getaffinity(0))
 data=read_manifest(a.manifest,a.manifest_sha256);rows=[r for r in data['rows'] if r['sequence_id']==a.sequence];assert len(rows)==1;row=rows[0]
 archive=(a.archive_root/row['source_task']/(row['artifact']+'.tar.gz')) if a.archive_root else Path(row['archive_path'])
 assert archive.is_file() and archive.stat().st_size==row['archive_bytes'] and sha(archive)==row['archive_sha256']
 a.output=a.output.absolute();assert a.output.parent.exists() and not a.output.exists()
 assert shutil.disk_usage(a.output.parent).free>sum(m['bytes'] for m in row['storage']['members'])+admission['reserved_shared_disk_bytes']
 a.output.mkdir();started=time.monotonic();failure=None
 try:
  runtime=a.output/'runtime';expectation=stage_frozen_runtime(a.runtime_package,runtime,data['source_bindings'],row['source_task']);assert expectation==data['source_expectation_sha256_by_producer'][row['source_task']];entry=load_entry(runtime,expectation)
  selected=a.output/'sequence';entry.materialize_sequence(archive,row['storage'],selected)
  nativeplan=json.loads((selected/'plan.json').read_bytes());nativereceipt=json.loads((selected/'receipt.json').read_bytes())
  provenance=validate_native(nativeplan,nativereceipt,row['source_task'],data['published_plan'],data['source_bindings'])
  events=[e for e in data['events']['events'] if e['sequence_id']==a.sequence];assert events
  native=entry.verify_native_sequence(selected,row['storage'],data['published_plan'],events)
  factor_path=runtime/'portable_sequence_factors_candidate.py';assert sha(factor_path)==entry.FACTOR_ENTRY_SHA
  spec=importlib.util.spec_from_file_location('mixed_teacher_factors',factor_path);factors=importlib.util.module_from_spec(spec);spec.loader.exec_module(factors)
  from relocated_references import RelocatedReferences
  inventory=runtime/'target-reference-transport-inventory-20261021.json';assert sha(inventory)=='7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688'
  relocation=RelocatedReferences(a.reference_bundle,inventory,sha(inventory));references=factors.load_references(data['published_plan'],relocation=relocation);factors.verify_reference_files(references,data['published_plan'],relocation=relocation)
  dbrow=next(m for m in row['storage']['members'] if m['path'].endswith('.sqlite'));database=selected/dbrow['path']
  result=entry.verify_targets(database,dbrow,sequence=a.sequence,configuration=data['published_plan']['configuration'],events=events,progress=lambda x:print(json.dumps({'phase':'frozen_target_progress','sequence':a.sequence,'progress':x}),flush=True))
  result['original_factors']=factors.verify_sequence(database,dbrow,sequence=a.sequence,references=references)
  factors.verify_reference_files(references,data['published_plan'],relocation=relocation)
  assert native['labels']==result['numeric']['labels']==result['trajectory']['labels']==row['serialized_counts']['labels']
  assert sha(a.manifest)==a.manifest_sha256 and sha(archive)==row['archive_sha256'] and sha(factor_path)==entry.FACTOR_ENTRY_SHA
  result.update(sequence_id=a.sequence,source_task=row['source_task'],collection_task=NEW,manifest_sha256=a.manifest_sha256,archive_sha256=row['archive_sha256'],source_provenance=provenance,native_streams=native,original_frozen_entry_sha256=ORIGINAL_ENTRY_SHA,verification_entry_sha256=ENTRY_SHA,verification_reader_sha256=READER_SHA,original_input_manifest_sha256=ORIGINAL_MANIFEST_SHA,source_expectation_sha256=expectation,driver_sha256=sha(Path(__file__)),rank=row['rank'],submitted_plan_sha256=hashlib.sha256(entry.canonical(data['published_plan'])).hexdigest(),factor_entry_sha256=entry.FACTOR_ENTRY_SHA,full46_teacher_accepted=False,priority_training_admitted=False)
  with (a.output/'independent-targets.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 except BaseException:
  import traceback
  failure=traceback.format_exc();raise
 finally:
  with (a.output/'execution.json').open('x') as f:json.dump({'sequence':a.sequence,'source_task':row['source_task'],'wall_seconds':time.monotonic()-started,'failure':failure,'automatic_retry':False,'full46_teacher_accepted':False},f,indent=2)
if __name__=='__main__':main()
