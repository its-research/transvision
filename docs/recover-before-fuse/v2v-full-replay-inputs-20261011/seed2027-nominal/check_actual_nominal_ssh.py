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
from transvision.models.event_track_v2x.paper_nominal_admission import validate
pins={'train':('0f2766512168afeade5371684c30b478022f7212d317f926490b016ffa19c7db',14210,32),'official_test':('88c4d428083adf316e62634412a5e7b608b045f3f546f7584a92249e243eefd4',3986,9)}
results=[]
sidecars=base/'nominal-sidecars-seed2027-20261011'
pins_sidecars={'official_test-admission.json': {'sha256': '38590600912175c987436b742685953296f8eb98b7151a118fed0ca2efb86f63', 'bytes': 915}, 'official_test-formal_config.json': {'sha256': '40479859c407db27cc7e609c889a447057319905f94e887769ef919d57004334', 'bytes': 458}, 'official_test-mapping.json': {'sha256': '69a708ee9a532346bce05becc43183a0204307b0bf59baba6d4e8b4515e548db', 'bytes': 194506}, 'official_test-projection.json': {'sha256': '5662c02a999eac83e8523f4cd0f483721fd49b2f5cfd19ea8bdf7471af42d61a', 'bytes': 2496527}, 'official_test-seed2027-delay0us-candidate.jsonl': {'sha256': '3f9bd33204681ae7dc5801ae3563955c96d5f6c357c8ea20bbcbec36d997ac5d', 'bytes': 1263471}, 'official_test-seed2027-delay100000us-candidate.jsonl': {'sha256': '48ff0cf7c3e45cb9638c342153972f07b3728ebcb6539d427a4d2a4952004a07', 'bytes': 1263534}, 'official_test-seed2027-delay200000us-candidate.jsonl': {'sha256': 'f6f0c5efdaa86bc655fd3f59f918a23ccc286865e3e60cba272631f46d25ec16', 'bytes': 1261635}, 'official_test-source_clock.json': {'sha256': 'd50ff03e46e0122bcebe2ef4e234b4140921c630c25dff1daea7e51e8c79d912', 'bytes': 189}, 'train-admission.json': {'sha256': '097b6973afe4f25e161ea581ed8c9bdea1ceb1ce89a80b6ebd4729f4a92911a9', 'bytes': 883}, 'train-formal_config.json': {'sha256': '40479859c407db27cc7e609c889a447057319905f94e887769ef919d57004334', 'bytes': 458}, 'train-mapping.json': {'sha256': '4b920539977b1ed6781cb2bfe983ff6dc6b81341a209459d0802ffd0eae9f41c', 'bytes': 692515}, 'train-projection.json': {'sha256': 'db03624f5c67ac4a747d0af9866842fa01fd2634f8bd004ef81643a329a3a1e8', 'bytes': 8944609}, 'train-seed2027-delay0us-candidate.jsonl': {'sha256': '39db085c08b766a0ada2c81535306a3ce29f9cdd721a6cce5f1d22f82d3ab51b', 'bytes': 4502535}, 'train-seed2027-delay100000us-candidate.jsonl': {'sha256': 'd8317ba0309d82c33f6ef1efec95aafb3aa4d3f673ae4923b23d2991d5dd77fe', 'bytes': 4502758}, 'train-seed2027-delay200000us-candidate.jsonl': {'sha256': 'f5cf66d550372543c909298fd649a6990f393bea2163c66ce0d5f5afa3815b04', 'bytes': 4496007}, 'train-source_clock.json': {'sha256': 'd50ff03e46e0122bcebe2ef4e234b4140921c630c25dff1daea7e51e8c79d912', 'bytes': 189}}
for name,pin in pins_sidecars.items():
 raw=(sidecars/name).read_bytes();assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
for split,(sha,n,ns) in pins.items():
 start=time.monotonic();cache=NativePaperCache(base/'full-cache-seed2027-1857db08'/split,sha)
 m=json.loads(cache.manifest_json);assert len(cache.index)==n and len(m['sequences'])==ns
 results.append(dict(split=split,manifest_sha256=sha,source_frames=len(cache.index),sequences=len(m['sequences']),detections=m['detection_count'],seconds=time.monotonic()-start))
 admission=sidecars/f'{split}-admission.json';ah=hashlib.sha256(admission.read_bytes()).hexdigest()
 for delay in (0,100000,200000):
  schedule=sidecars/f'{split}-seed2027-delay{delay}us-candidate.jsonl'
  events=[json.loads(x) for x in schedule.read_bytes().splitlines()]
  binding=validate(cache,events,{'nominal_schedule':dict(remote_delay_us=delay,deadline_us=100000,max_age_us=100000)},str(admission),ah)
  results.append(dict(split=split,delay_us=delay,events=len(events),binding=binding))
 del cache
out=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),actual_native_cache_constructor_passed=True,results=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_affinity=sorted(os.sched_getaffinity(0)),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],tracking_replay_executed=False,scientific_acceptance=False)
print(json.dumps(out),flush=True)
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=script,text=True,capture_output=True)
(R/'SSH112-actual-nominal-admission-stdout.txt').write_text(p.stdout);(R/'SSH112-actual-nominal-admission-stderr.txt').write_text(p.stderr)
o=dict(exit_code=p.returncode,script_sha256=hashlib.sha256(script.encode()).hexdigest(),stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest(),result=json.loads(p.stdout) if p.returncode==0 else None)
(R/'SSH112-actual-nominal-admission-result.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o));raise SystemExit(p.returncode)
