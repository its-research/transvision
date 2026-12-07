from pathlib import Path
import json,hashlib,sys
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');sys.path.insert(0,str(p));import launch_forest_rank7_eta_ssh112 as base
bundle=p/'semantic-adapter-linux-package-20261019';assert not bundle.exists();h=base.HARNESS.replace("'--network','host'","'--network','none'").replace("'network':'host'","'network':'none'").replace("'--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle,dst=/Volumes/Data/test/recover-before-fuse,readonly',","'--mount','type=bind,src='+str(r/'frozen')+',dst=/Volumes/Data/test/recover-before-fuse/source-freezes,readonly',").replace(" '--env','CUDA_VISIBLE_DEVICES='"," '--env','OPENBLAS_NUM_THREADS=1','--env','OMP_NUM_THREADS=1',\n '--env','CUDA_VISIBLE_DEVICES='")
files={'harness.py':h.encode()};old=p/'rank7-eta-package-20261019'
for n in ['shared_storage_supervisor_candidate.py','shared_storage_lease_candidate.py','conditional_container_supervisor_candidate.py','conditional_container_wall_guard_candidate.py','exact_container_wall_guard.py','eta_guard_observation_candidate.py','durable_eta_log_candidate.py','conditional_eta_extension_candidate.py','storage_stage_eta_candidate.py']:
 files[n]=(old/n).read_bytes()
for n in ['semantic_sequence_adapter_candidate.py','load_frozen_semantic_oracles_candidate.py','rank_durable_eta_observer_candidate.py']:files[n]=(p/n).read_bytes()
source=Path('/Volumes/Data/test/recover-before-fuse/source-freezes');driver=source/'rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004';freeze=json.loads((driver/'source-freeze.json').read_bytes());paths=[driver/'source-freeze.json',*[driver/n for n in freeze['sources']],*[Path(x['path']) for x in freeze['unchanged_independent_sources']],source/'rbf-independent-identity-forest-audit-v1-20261001/oracle.py']
for path in paths:files['frozen/'+str(path.relative_to(source))]=path.read_bytes()
controls=(p/'check_semantic_adapter_controls_20261019.py').read_text().replace(str(p),'/job').replace("(p/'semantic-adapter-local-controls-20261019.json')","(Path('/output')/'controls.json')")
files['controls.py']=controls.encode()
files['job.py']=b'''import os,sys,json,hashlib,resource,runpy
from pathlib import Path
r=Path('/job');out=Path('/output');request=json.load(sys.stdin)
assert os.sched_getaffinity(0)=={0}
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
cg=Path('/sys/fs/cgroup');assert int((cg/'memory.max').read_text())==2147483648 and int((cg/'memory.swap.max').read_text())==0
quota,period=(cg/'cpu.max').read_text().split();assert int(quota)==int(period)
resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
for n,h in request['source_pins'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
(out/'tmp').mkdir();os.environ['TMPDIR']=str(out/'tmp');sys.path.insert(0,str(r))
from rank_durable_eta_observer_candidate import RankETAObserver
observer=RankETAObserver(out/'eta.jsonl',attempt_id='rbf-semantic-adapter-controls-20261019',max_bytes=67108864)
try:
 observer(dict(stage='frozen_semantic_controls',completed=0,unit='completed_controls'))
 runpy.run_path(str(r/'controls.py'),run_name='__main__')
 result=json.loads((out/'controls.json').read_bytes());assert result['passed']==12
 observer(dict(stage='frozen_semantic_controls',completed=12,unit='completed_controls',outcome='completed'))
 observer.close()
 result.update(status='completed',CPU_affinity=[0],RAM_bytes=2147483648,swap_bytes=0,CUDA_disabled=True,network_disabled=True,memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=request['source_pins'])
 raw=json.dumps(result,indent=2).encode();(out/'result.json').write_bytes(raw);(out/'terminal.json').write_text(json.dumps(dict(status='completed',result_sha256=hashlib.sha256(raw).hexdigest())))
except BaseException:
 observer.close(failed=True)
 raise
'''
q=json.loads((old/'qualification-contract.json').read_bytes());q['resource_contract']['wall_seconds']=240;q['eta_extension']['attempt_id']='rbf-semantic-adapter-controls-20261019';q['scope']='local orchestration controls and unchanged frozen imports on Linux; no real database acceptance';files['qualification-contract.json']=json.dumps(q).encode()
for n,b in files.items():
 if n.endswith('.py'):compile(b,n,'exec')
pins={n:hashlib.sha256(b).hexdigest() for n,b in files.items()};files['source-pins.json']=json.dumps(pins).encode();bundle.mkdir()
for n,b in files.items():
 f=bundle/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
print(json.dumps({'package':str(bundle),'files':len(files),'bytes':sum(map(len,files.values())),'remote_execution':False}))
