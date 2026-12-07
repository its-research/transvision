import subprocess,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
script=r'''
import os,sys,resource,json,hashlib,time,datetime
from pathlib import Path
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.dont_write_bytecode=True
base=Path('/home/lbin/rbf-independent-native-20261011')
sys.path[:0]=[str(base/'import-probe-dbaf7325'),str(base/'cpu312-torch241/site')]
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
pins={'train':('0f2766512168afeade5371684c30b478022f7212d317f926490b016ffa19c7db',14210,32),'official_test':('88c4d428083adf316e62634412a5e7b608b045f3f546f7584a92249e243eefd4',3986,9)}
results=[]
for split,(sha,n,ns) in pins.items():
 start=time.monotonic();cache=NativePaperCache(base/'full-cache-seed2027-1857db08'/split,sha)
 m=json.loads(cache.manifest_json);assert len(cache.index)==n and len(m['sequences'])==ns
 results.append(dict(split=split,manifest_sha256=sha,source_frames=len(cache.index),sequences=len(m['sequences']),detections=m['detection_count'],seconds=time.monotonic()-start))
 del cache
out=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),actual_native_cache_constructor_passed=True,results=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_affinity=sorted(os.sched_getaffinity(0)),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],tracking_replay_executed=False,scientific_acceptance=False)
print(json.dumps(out),flush=True)
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=script,text=True,capture_output=True)
(R/'SSH112-native-cache-load-stdout.txt').write_text(p.stdout);(R/'SSH112-native-cache-load-stderr.txt').write_text(p.stderr)
o=dict(exit_code=p.returncode,script_sha256=hashlib.sha256(script.encode()).hexdigest(),stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest(),result=json.loads(p.stdout) if p.returncode==0 else None)
(R/'SSH112-native-cache-load-result.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o));raise SystemExit(p.returncode)
