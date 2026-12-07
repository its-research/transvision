"""Mocked lifecycle/source controls only; no fork, worker, GPU or model."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,random,sys
from types import SimpleNamespace
from unittest.mock import patch
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fork_candidate',P/'fork_gc_lifecycle.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
checks=[]
class Backend:
 def __init__(self,enabled=True,frozen=0):self.enabled=enabled;self.frozen=frozen;self.threshold=(700,10,10);self.log=[]
 def isenabled(self):return self.enabled
 def get_freeze_count(self):return self.frozen
 def get_threshold(self):return self.threshold
 def get_count(self):return (1,2,3)
 def disable(self):self.log.append('disable');self.enabled=False
 def enable(self):self.log.append('enable');self.enabled=True
 def freeze(self):self.log.append('freeze');self.frozen=12345
 def unfreeze(self):self.log.append('unfreeze');self.frozen=0

def check(name,fn,reject=False):
 try:fn()
 except (ValueError,RuntimeError):
  if not reject:raise
 else:
  if reject:raise AssertionError('invalid control accepted: '+name)
 checks.append(dict(name=name,passed=True,scope='mocked metadata/source only'))

for enabled in [True,False]:
 backend=Backend(enabled);pid=[100]
 with patch.object(m,'gc',backend),patch.object(m.os,'getpid',lambda:pid[0]),patch.object(m.multiprocessing,'get_context',lambda:SimpleNamespace(get_start_method=lambda:'fork')):
  before=random.getstate();w=m.ParentFreezeWindow();calls=[]
  def original(worker_id):
   assert backend.enabled and backend.frozen==12345;calls.append(worker_id);return ('original-return',worker_id)
  with w:
   assert backend.frozen==12345 and not backend.enabled
   init=m.OriginalWorkerInitializerAfterFreeze(original,w)
   check('reject_parent_as_worker_'+str(enabled),lambda:init(0),True)
   pid[0]=101;assert init(3)==('original-return',3) and calls==[3]
   check('reject_wrong_worker_id_'+str(enabled),lambda:init(-1),True)
   pid[0]=100
  assert backend.enabled is enabled and backend.frozen==0 and backend.threshold==(700,10,10)
  assert random.getstate()==before and w.after['thresholds']==w.before['thresholds']
  check('parent_flags_restore_original_initializer_once_RNG_untouched_'+str(enabled),lambda:None)
  check('reject_reusing_same_fork_window_'+str(enabled),lambda:w.__enter__(),True)

backend=Backend();pid=[200]
with patch.object(m,'gc',backend),patch.object(m.os,'getpid',lambda:pid[0]),patch.object(m.multiprocessing,'get_context',lambda:SimpleNamespace(get_start_method=lambda:'fork')):
 w=m.ParentFreezeWindow()
 try:
  with w:raise RuntimeError('original iterator failure')
 except RuntimeError as e:assert str(e)=='original iterator failure'
 assert backend.enabled and backend.frozen==0 and not w.active
 check('original_parent_exception_not_swallowed_GC_restored',lambda:None)
 for mode in ['spawn','forkserver']:
  with patch.object(m.multiprocessing,'get_context',lambda mode=mode:SimpleNamespace(get_start_method=lambda:mode)):
   check('reject_unvalidated_start_method_'+mode,lambda:m.ParentFreezeWindow().__enter__(),True)
 backend.frozen=100
 check('reject_preexisting_permanent_objects_without_mutation',lambda:m.ParentFreezeWindow().__enter__(),True)
 assert backend.frozen==100;backend.frozen=0
 w=m.ParentFreezeWindow();w.__enter__();check('reject_nested_window_same_object',lambda:w.__enter__(),True)
 pid[0]=201;check('reject_child_attempt_to_restore_parent',lambda:w.__exit__(None,None,None),True)
 pid[0]=200;w.__exit__(None,None,None)
 w=m.ParentFreezeWindow();w.__enter__();init=m.OriginalWorkerInitializerAfterFreeze(lambda _:None,w);pid[0]=201;backend.frozen=0
 check('reject_missing_inherited_frozen_heap',lambda:init(0),True)
 backend.frozen=12345;pid[0]=200;w.__exit__(None,None,None)
source=(P/'fork_gc_lifecycle.py').read_text();ast.parse(source,feature_version=(3,8))
for node in ast.walk(ast.parse(source)):
 if isinstance(node,ast.Call):
  name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ''
  assert name not in ['collect','set_threshold','setrlimit','sched_setaffinity','kill','killpg','fork','Popen','run','manual_seed','seed','set_num_threads']
check('no_collection_forced_thresholds_limits_signals_fork_or_seed_calls',lambda:None)
for filename,digest in [('cpython-v3.8.20-gc.rst','d5d80666557c4ba6fdd268f8b242449939ce31a510a0e088de01057fd75ac12c'),('pytorch-v1.13.0-data.rst','82501627214ab5987c4428caa47c35cb6bf616b2ceb9c7f46c667d84f3d9e813')]:
 assert hashlib.sha256((P/'primary-sources'/filename).read_bytes()).hexdigest()==digest
check('exact_runtime_version_primary_document_sources_bound',lambda:None)
report=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),entry_sha256=hashlib.sha256(source.encode()).hexdigest(),actual_worker_processes_started=0,actual_Linux_fork_or_pipeline_tested=False,model_or_optimizer_executed=False,parent_generation_age_and_count_invariance_not_claimed=True,COW_root_cause_not_proven=True,OOM_fixed=False,published=False)
(P/'gc-lifecycle-mocked-source-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=len(checks),actual_Linux_test=False,model_executed=False,OOM_fixed=False)))
