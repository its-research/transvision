import os,sys,json,hashlib,resource,runpy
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
observer=RankETAObserver(out/'eta.jsonl',attempt_id='rbf-semantic-receiver-controls-20261019',max_bytes=67108864)
try:
 observer(dict(stage='frozen_semantic_controls',completed=0,unit='completed_controls'))
 runpy.run_path(str(r/'controls.py'),run_name='__main__')
 result=json.loads((out/'controls.json').read_bytes());assert result['passed']==1208
 observer(dict(stage='frozen_semantic_controls',completed=1208,unit='completed_controls',outcome='completed'))
 observer.close()
 result.update(status='completed',CPU_affinity=[0],RAM_bytes=2147483648,swap_bytes=0,CUDA_disabled=True,network_disabled=True,memory_peak_bytes=int((cg/'memory.peak').read_text()),source_pins=request['source_pins'])
 raw=json.dumps(result,indent=2).encode();(out/'result.json').write_bytes(raw);(out/'terminal.json').write_text(json.dumps(dict(status='completed',result_sha256=hashlib.sha256(raw).hexdigest())))
except BaseException:
 observer.close(failed=True)
 raise
