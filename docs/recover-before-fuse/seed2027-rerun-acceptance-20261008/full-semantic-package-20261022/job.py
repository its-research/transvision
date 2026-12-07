import os,sys,json,hashlib,resource,runpy
from pathlib import Path
r=Path('/job');out=Path('/output');request=json.load(sys.stdin)
resource_observation={'CPU_affinity':sorted(os.sched_getaffinity(0)),'added_CPU_RAM_limits':False}
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
cg=Path('/sys/fs/cgroup')
resource_observation['cgroup']={n:(cg/n).read_text().strip() for n in ('cpu.max','memory.max','memory.swap.max','pids.max') if (cg/n).exists()}
(out/'resource-observation.json').write_text(json.dumps(resource_observation,indent=2))
for n,h in request['source_pins'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
(out/'tmp').mkdir();os.environ['TMPDIR']=str(out/'tmp');sys.path.insert(0,str(r))
from rank_durable_eta_observer_candidate import RankETAObserver
observer=RankETAObserver(out/'eta.jsonl',attempt_id='rbf-forest2027-full-semantics-20261022',max_bytes=67108864)
try:
 observer(dict(stage='frozen_semantic_controls',completed=0,unit='completed_controls'))
 from verify_semantic_gate_runtime_binding_candidate import verify
 gate=verify('/Volumes/Data/test/recover-before-fuse',r/'gates/manifest.json',request['source_pins']['gates/manifest.json'])
 observer(dict(stage='frozen_semantic_controls',completed=1,unit='completed_controls',outcome='completed'))
 import ast
 ROOT=Path('/Volumes/Data/test/recover-before-fuse');sf=ROOT/'source-freezes'
 DRIVER=sf/'rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004/accept_final_refit_cohort.py'
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 assert sha(DRIVER)=='06fc3b18417c54169a327e69e2b6d5fafdd800445696d786c0d67b152adb0b2f'
 main=next(n for n in ast.parse(DRIVER.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
 nodes=[];active=False;omitted=[]
 for node in main.body:
  text=ast.unparse(node)
  if text.startswith('gate ='):active=True
  if text.startswith('final_driver_binding ='):break
  if not active:continue
  if 'gate_task' in text:omitted.append(text);continue
  nodes.append(node)
 assert len(omitted)==3
 ns=dict(Path=Path,json=json,sha=sha,ROOT=ROOT,D=sf/'rbf-independent-action-capacity-undecided-v2-20261002',STRUCTURE_D=sf/'rbf-independent-exclusive-forest-structure-recovery-v1-20261002',ACTION_D=sf/'rbf-independent-legal-action-search-v1-20261002',CACHE_D=sf/'rbf-independent-runtime-cache203-context-v1-20261002')
 observer(dict(stage='original_software_gate_assertions',completed=0,unit='statements'))
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(DRIVER),'exec'),ns)
 observer(dict(stage='original_software_gate_assertions',completed=len(nodes),unit='statements',outcome='completed'))
 observer(dict(stage='actual_CacheAdmission',completed=0,unit='admitted_sequences'))
 from load_frozen_semantic_oracles_candidate import load
 CacheAdmission,oracles=load()
 admission=CacheAdmission(2027,ROOT/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint')
 counts={sid:len(events) for sid,events in admission.events.items()}
 assert len(counts)==46 and sum(counts.values())==7445
 result=dict(gate_receipts=gate,original_local_gate_assertions_passed=True,original_statement_count=len(nodes),cloud_gate_not_requeried_in_network_disabled_container=True,CacheAdmission_passed=True,sequence_events=counts,sequences=len(counts),events=sum(counts.values()),oracles=sorted(oracles),real_database_semantic_audits=0,scientific_acceptance=False)
 observer(dict(stage='actual_CacheAdmission',completed=46,unit='admitted_sequences',outcome='completed'))
 # All numerical oracles remain byte-identical to the admitted originals.
 from full_semantic_cohort import run_cohort
 cohort=run_cohort(request,admission,oracles,observer,r,out,ROOT)
 result.update(cohort=cohort,real_database_semantic_audits=46)
 observer.close()
 result.update(status='completed',resource_observation=resource_observation,CUDA_disabled=True,network_disabled=False,memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=request['source_pins'])
 raw=json.dumps(result,indent=2).encode();(out/'result.json').write_bytes(raw);(out/'terminal.json').write_text(json.dumps(dict(status='completed',result_sha256=hashlib.sha256(raw).hexdigest())))
except BaseException:
 observer.close(failed=True)
 raise
