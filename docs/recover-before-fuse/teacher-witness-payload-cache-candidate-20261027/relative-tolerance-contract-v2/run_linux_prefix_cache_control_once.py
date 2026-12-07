"""Paired full8-event/26049-label frozen target+trajectory control. Linux-only numerical execution; preflight never computes targets."""
from pathlib import Path
import argparse,ast,math,datetime,hashlib,importlib.util,json,os,platform,shutil,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(path,value):
 with Path(path).open('x') as f:f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def functions(raw):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
def validate(manifest,digest):
 assert not sys.flags.optimize and sha(manifest)==digest
 m=json.loads(Path(manifest).read_bytes());assert m['kind']=='teacher_payload_cache_full8_frozen_numeric_control_v1' and m['control_entry_sha256']==sha(__file__)
 for name,row in m['input_files'].items():
  f=HERE/'control-inputs'/name;assert f.is_file() and not f.is_symlink() and f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
 base=HERE/'control-inputs/source/verify_portable_sequence_targets_candidate.py';new=HERE/'control-inputs/candidate-entry.py';assert functions(base.read_bytes())==functions(new.read_bytes())
 old=m['original_reader_sha256'];fresh=m['candidate_reader_sha256'];assert base.read_text().count(old)==1 and base.read_text().replace(old,fresh)==new.read_text()
 original_reader=HERE/'control-inputs/source/independent-storage-v2/compact_teacher_live_reader.py';cached_reader=HERE/'control-inputs/candidate-reader.py';assert sha(original_reader)==old and sha(cached_reader)==fresh and functions(original_reader.read_bytes())==functions(cached_reader.read_bytes())
 plan=json.loads((HERE/'control-inputs/frozen-plan.json').read_bytes());asset=json.loads((HERE/'control-inputs/events.json').read_bytes());assert len(asset['events'])==7445 and len(asset['origin_us_by_sequence'])==46 and sha(HERE/'control-inputs/events.json')==plan['events']['sha256']
 events=[e for e in asset['events'] if e['sequence_id']=='0000'][:8];assert len(events)==8
 expected=json.loads((HERE/'control-inputs/original-prefix-targets.json').read_bytes());assert expected['independent_target_recomputation_passed'] and expected['independent_trajectory_passed'];assert expected['results']['candidate']['result']['numeric']['labels']==26049
 return m,plan,events,expected['results']['candidate']['result']
def admission(args,m):
 assert platform.system()=='Linux' and platform.machine()=='x86_64','Linux x86_64 resource admission required; do not bypass on Mac'
 for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(k)=='1'
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('NVIDIA_VISIBLE_DEVICES')=='void'
 assert args.admission and args.admission_sha256 and sha(args.admission)==args.admission_sha256
 r=json.loads(Path(args.admission).read_bytes());assert r['purpose']=='teacher_witness_payload_cache_control' and r['resource_admission_passed'] and r['CUDA_disabled'];assert set(r['CPU_affinity'])==set(os.sched_getaffinity(0));assert r['physical_GPU_nonoverlap_verified']
 available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024;assert available>=2*1024**3
 db=Path(args.database).absolute();assert db.is_file() and not any(p.is_symlink() for p in (db,*db.parents)) and db.stat().st_size==m['database']['bytes'] and sha(db)==m['database']['sha256'];return db,r

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--execute-once',action='store_true');p.add_argument('--database',type=Path);p.add_argument('--admission',type=Path);p.add_argument('--admission-sha256');p.add_argument('--output',type=Path);p.add_argument('--child-variant',choices=['original','cached']);args=p.parse_args();m,plan,events,expected=validate(args.manifest,args.manifest_sha256)
 if not args.execute_once:print(json.dumps({'source_preflight_passed':True,'numeric_execution':False,'events':8,'labels':26049,'Linux_required_for_execution':True}));return
 database,r=admission(args,m);assert args.output and args.output.is_absolute()
 if args.child_variant:
  root=args.output/args.child_variant;runtime=root/'runtime';assert root.is_dir() and runtime.is_dir() and not (root/'result.json').exists()
  for name,pin in m['input_files'].items():
   if name.startswith('source/'):
    relative=name[len('source/'):];expected_sha=pin['sha256']
    if args.child_variant=='cached' and relative=='verify_portable_sequence_targets_candidate.py':expected_sha=m['input_files']['candidate-entry.py']['sha256']
    if args.child_variant=='cached' and relative=='independent-storage-v2/compact_teacher_live_reader.py':expected_sha=m['candidate_reader_sha256']
    assert sha(runtime/relative)==expected_sha
  sys.path.insert(0,str(runtime));entry_path=runtime/'verify_portable_sequence_targets_candidate.py';spec=importlib.util.spec_from_file_location('paired_cache_frozen_entry',entry_path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);start=time.monotonic();cpu=time.process_time()
  result=module.verify_targets(database,m['database'],sequence='0000',configuration=plan['configuration'],events=events,progress=lambda v:print(json.dumps({'variant':args.child_variant,'progress':v}),flush=True))
  assert sha(database)==m['database']['sha256'];assert result['numeric']['labels']==result['trajectory']['labels']==26049 and result['events']==8
  write(root/'result.json',{'result':result,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'entry_sha256':sha(entry_path),'database_sha256':sha(database),'control_entry_sha256':sha(__file__),'variant':args.child_variant});return
 assert not args.output.exists() and args.output.parent.is_dir() and shutil.disk_usage(args.output.parent).free>=512*1024**2
 args.output.mkdir();write(args.output/'binding.json',{'at':datetime.datetime.now().astimezone().isoformat(),'manifest_sha256':args.manifest_sha256,'database_sha256':m['database']['sha256'],'resource_admission_sha256':args.admission_sha256,'control_entry_sha256':sha(__file__),'teacher_mutation':False,'automatic_retry':False})
 try:
  for variant in ['original','cached']:
   root=args.output/variant;root.mkdir();runtime=root/'runtime';shutil.copytree(HERE/'control-inputs/source',runtime)
   if variant=='cached':
    shutil.copyfile(HERE/'control-inputs/candidate-reader.py',runtime/'independent-storage-v2/compact_teacher_live_reader.py');shutil.copyfile(HERE/'control-inputs/candidate-entry.py',runtime/'verify_portable_sequence_targets_candidate.py')
   cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--manifest',str(args.manifest.resolve()),'--manifest-sha256',args.manifest_sha256,'--execute-once','--database',str(database),'--admission',str(args.admission.resolve()),'--admission-sha256',args.admission_sha256,'--output',str(args.output),'--child-variant',variant]
   with (root/'numeric.log').open('x') as log:
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    while True:
     try:code=child.wait(timeout=60);break
     except subprocess.TimeoutExpired:print(json.dumps({'phase':'paired_prefix_numeric_running','variant':variant,'PID':child.pid}),flush=True)
   assert code==0,variant+' independent control failed; preserve and do not automatically retry'
  reports={v:json.loads((args.output/v/'result.json').read_bytes()) for v in ['original','cached']}
  def core(value,reference=False):
   v=json.loads(json.dumps(value));v.pop('oracle_sources')
   for kind in ['numeric','trajectory']:
    v[kind].pop('elapsed_seconds');assert v[kind]['atol']==v[kind]['rtol']==1e-8 and math.isfinite(v[kind]['max_abs_error']) and v[kind]['max_abs_error']>=0
    if reference:v[kind].pop('max_abs_error')
   return v
  assert core(reports['original']['result'])==core(reports['cached']['result'])
  for variant,report in reports.items():
   assert core(report['result'],True)==core(expected,True)
   sources=dict(expected['oracle_sources'])
   if variant=='cached':sources['compact_teacher_live_reader.py']=m['candidate_reader_sha256']
   assert report['result']['oracle_sources']==sources
  assert sha(database)==m['database']['sha256'];write(args.output/'paired-comparison.json',{'at':datetime.datetime.now().astimezone().isoformat(),'complete8_event26049_label_numeric_and_trajectory_pair_exact':True,'historical_reference_values_exact_except_elapsed_and_float_error_summary':True,'original_1e_minus8_oracle_tolerance_preserved':True,'reports':reports,'original_live_teacher_modified':False,'factor_gate_not_replaced':True,'full46_accepted':False,'priority_training_admitted':False,'formal_isolated_resource_comparison':False})
  print(json.dumps({'full8_event26049_label_control_passed':True,'full46_accepted':False}),flush=True)
 except BaseException as error:
  write(args.output/'failure.json',{'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False});raise
if __name__=='__main__':main()
