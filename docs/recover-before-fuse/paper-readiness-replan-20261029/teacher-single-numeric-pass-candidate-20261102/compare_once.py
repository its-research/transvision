"""New full0087 control; exact one-shot authority required. No execution on import."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,resource,subprocess,sys,time
H=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
T=B/'local-workspace/transvision/docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027'
SOURCE=T/'relative-tolerance-contract-v2/control-inputs/source/independent-storage-v2'
READER=T/'full46-source-preserving-candidate/a100-full46-payload-cache-preparation-20261028/entry/verification-reader.py'
JUMPS=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/prefix-jumps-once-candidate/jumps_once.py'
DB_SHA='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
DB_BYTES=104509440
SCOPE='teacher3407_guarded_single_numeric_pass_full0087_control_once'
PINNED={SOURCE/'oracle.py':'686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78',SOURCE/'trajectory.py':'6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b',SOURCE/'frozen_tree.py':'24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8',SOURCE/'frozen_action.py':'671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a',SOURCE/'compact_teacher_live_oracle_adapter.py':'3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8',READER:'42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720',JUMPS:'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load(name,path,register=False):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
 if register:assert name not in sys.modules;sys.modules[name]=m
 s.loader.exec_module(m);return m

def validate_authority(g,manifest_sha):
 assert g['approved'] is True and g['direct_human_reply_received'] is True
 assert g['scope']==SCOPE and type(g['execution_count']) is int and g['execution_count']==1
 assert g['automatic_retry'] is False and g['manifest_SHA256']==manifest_sha
 assert g['database_SHA256']==DB_SHA and g['events']==20 and g['labels_per_phase']==17307
 assert g['semantic_ATOL_RTOL']==[1e-8,1e-8]
 assert g['no_new_resource_caps'] is True and g['no_GPU_disabling'] is True
 assert g['existing_tasks_preserved'] is True and g['running_worker_switch_authorized'] is False

def sources(manifest,expected):
 assert sha(manifest)==expected;m=json.loads(manifest.read_bytes());assert m['scope']==SCOPE
 for n,pin in m['candidate_files'].items():
  assert Path(n).name==n and sha(H/n)==pin
 for p,pin in PINNED.items():assert sha(p)==pin,str(p)
 assert m['database_SHA256']==DB_SHA and m['database_bytes']==DB_BYTES
 return m

def environment():
 import numpy,scipy,scipy.linalg
 return dict(Python=sys.version,platform=sys.platform,numpy=numpy.__version__,scipy=scipy.__version__,
  affinity_observed=sorted(os.sched_getaffinity(0)),RLIMIT_AS_observed=list(resource.getrlimit(resource.RLIMIT_AS)),
  inherited_thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_THREAD_TIMEOUT')},
  CUDA_VISIBLE_DEVICES_observed=os.environ.get('CUDA_VISIBLE_DEVICES'),new_limits_added=False)

def run_child(a):
 m=sources(a.manifest,a.manifest_sha256);g=json.loads(a.authorization.read_bytes());validate_authority(g,a.manifest_sha256)
 assert a.database==Path('/input/original0087.sqlite') and a.output==Path('/output/once')
 start=json.loads((a.output/'parent-start.json').read_bytes());assert start['manifest_SHA256']==a.manifest_sha256 and start['authorization_SHA256']==sha(a.authorization)
 save(a.output/(a.child+'-start.json'),dict(at=now(),PID=os.getpid(),phase=a.child,environment=environment(),original_sources={str(p):v for p,v in PINNED.items()}))
 assert a.database.stat().st_size==DB_BYTES and sha(a.database)==DB_SHA
 reader=load('compact_teacher_live_reader',READER,True)
 adapter=load('single_pass_original_adapter',SOURCE/'compact_teacher_live_oracle_adapter.py')
 trajectory=load('single_pass_original_trajectory',SOURCE/'trajectory.py');numeric=trajectory.numeric
 jumps=load('single_pass_original_jumps',JUMPS)
 candidate=load('guarded_single_numeric_pass',H/'guarded_single_pass.py')
 original_tree=numeric.RootTree;derived,tree_proof=jumps.checked_method(original_tree._verify)
 assert tree_proof['reverse_transform_full_AST_equals_original']
 class SameTree(original_tree):
  def _verify(self):return derived(self)
 for name in ('__init__','cut','upper','ancestor'):assert getattr(SameTree,name) is getattr(original_tree,name)
 numeric.RootTree=numeric.tree_module.IndependentRootTree=SameTree
 original=numeric.verify_candidate;count=0;aggregate=hashlib.sha256();begin=time.perf_counter();cpu=time.process_time()
 baseline_phase='numeric' if a.child=='baseline-numeric' else 'trajectory'
 q=a.output/(a.child+'-requests.bin');r=a.output/(a.child+'-results.bin')
 with q.open('xb') as qr,r.open('xb') as rr:
  def observed(record,context,config,witness):
   nonlocal count
   request=hashlib.sha256(canonical([record,context,config])).digest()
   result=original(record,context,config,witness);count+=1
   material=dict(ordinal=count,component=record['component'],before=record['probe_witness']['before_sha256'],after=record['probe_witness']['after_sha256'],result=result)
   qr.write(request);rr.write(hashlib.sha256(canonical(material)).digest());aggregate.update(canonical(material));aggregate.update(b'\n')
   if count%2000==0:print(json.dumps(dict(at=now(),phase=a.child,labels=count,wall_seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu)),flush=True)
   return result
  numeric.verify_candidate=observed
  try:
   if a.child=='candidate':
    with adapter.bind_compact_sqlite(a.database,DB_SHA,[(numeric,PINNED[SOURCE/'oracle.py']),(trajectory,PINNED[SOURCE/'trajectory.py'])]) as bridge:
     report=candidate.verify_database(numeric,trajectory,a.database,DB_SHA,progress=lambda x:print(json.dumps(x),flush=True));assert bridge.open_count==2
   else:
    module=numeric if baseline_phase=='numeric' else trajectory
    with adapter.bind_compact_sqlite(a.database,DB_SHA,[(module,PINNED[SOURCE/(baseline_phase.replace('numeric','oracle')+'.py')])]) as bridge:
     report=module.verify_database(a.database,DB_SHA,progress=lambda x:print(json.dumps(x),flush=True));assert bridge.open_count==1
  finally:numeric.verify_candidate=original;numeric.RootTree=numeric.tree_module.IndependentRootTree=original_tree
  qr.flush();rr.flush();os.fsync(qr.fileno());os.fsync(rr.fileno())
 assert report['events']==20 and report['labels']==count==17307
 assert q.stat().st_size==r.stat().st_size==17307*32
 assert sha(a.database)==DB_SHA
 save(a.output/(a.child+'-report.json'),dict(at=now(),phase=a.child,events=20,labels=count,result=report,
  label_result_aggregate_sha256=aggregate.hexdigest(),requests_SHA256=sha(q),results_SHA256=sha(r),
  wall_seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu,
  process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  tree_rewrite_proof=tree_proof,original_floating_point_source_unchanged=True,formal_same_resource_repeats=False))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--manifest-sha256',required=True);ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--database',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--child',choices=['baseline-numeric','baseline-trajectory','candidate']);a=ap.parse_args()
 sources(a.manifest,a.manifest_sha256);validate_authority(json.loads(a.authorization.read_bytes()),a.manifest_sha256)
 assert sys.platform=='linux' and not sys.flags.optimize
 assert a.database==Path('/input/original0087.sqlite') and a.output==Path('/output/once')
 if a.child:return run_child(a)
 assert not a.output.exists();a.output.mkdir();begun=time.perf_counter()
 save(a.output/'parent-start.json',dict(at=now(),manifest_SHA256=a.manifest_sha256,authorization_SHA256=sha(a.authorization),automatic_retry=False,new_resource_limits=False))
 stages=[]
 for phase in ['baseline-numeric','baseline-trajectory','candidate']:
  phase_start=time.perf_counter();argv=[sys.executable,'-B',str(Path(__file__).absolute()),'--manifest',str(a.manifest),'--manifest-sha256',a.manifest_sha256,'--authorization',str(a.authorization),'--database',str(a.database),'--output',str(a.output),'--child',phase]
  with (a.output/(phase+'.stdout.log')).open('xb') as out,(a.output/(phase+'.stderr.log')).open('xb') as err:rc=subprocess.run(argv,stdout=out,stderr=err).returncode
  stages.append(dict(phase=phase,exit_code=rc,subprocess_wall_seconds=time.perf_counter()-phase_start))
  save(a.output/(phase+'-exit.json'),stages[-1])
  if rc:
   save(a.output/'terminal.json',dict(at=now(),status='failed',stages=stages,wall_seconds=time.perf_counter()-begun,automatic_retry=False));raise SystemExit(rc)
 save(a.output/'terminal.json',dict(at=now(),status='numeric_stages_completed_pending_independent_readback',stages=stages,wall_seconds=time.perf_counter()-begun,independent_readback_complete=False,automatic_retry=False,existing_tasks_modified=False))
if __name__=='__main__':main()
