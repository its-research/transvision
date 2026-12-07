import os,resource,json,hashlib,gc,datetime
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));resource.setrlimit(resource.RLIMIT_CPU,(600,600))
import numpy as np
roots={'1337': '/home/lbin/rbf-independent-native-20261011/seed1337-input-1fbc7d3cef6f', '2027': '/home/lbin/rbf-independent-native-20261011/seed2027-input-282a208a5563', '3407': '/home/lbin/rbf-independent-native-20261011/seed3407-input-1dee2f35c2bf'}
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'CPU_affinity':sorted(os.sched_getaffinity(0)),'address_space_limit_bytes':2147483648,'CUDA_disabled':True,'scientific_acceptance':False,'jobs':[]}
for seed,root in roots.items():
 root=Path(root);proof=json.loads((root/'stage-receipt.json').read_text());manifest=json.loads((root/'inputs/rows/manifest.json').read_text());rows=0;maximum=0;sequences=0
 for rec in manifest['shards']:
  p=root/'inputs/rows'/rec['path'];h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  assert h.hexdigest()==rec['sha256']==proof['members']['rows/'+rec['path']]
  with np.load(p,allow_pickle=False) as payload:a={k:payload[k] for k in ('features','source','information_us','arrival_us','mean','covariance','state_us','lengths','contexts','decision_us','node_id')}
  assert len(a['lengths'])==rec['nodes'];maximum=max(maximum,sum(x.nbytes for x in a.values()));rows+=rec['nodes'];sequences+=1;del a;gc.collect()
 assert sequences==32
 out['jobs'].append({'seed':int(seed),'sequences':sequences,'rows_loaded':rows,'maximum_one_sequence_array_bytes':maximum,'all_original_shard_SHA_verified':True})
out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(out))
