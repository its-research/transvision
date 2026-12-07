import json,hashlib,os,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
CASES=[{'seed': 1337, 'cache_root': '/home/lbin/rbf-independent-native-20261011/full-cache-seed1337-6174bec9', 'pins': {'train': 'e2223b7b47efe9e2e26d508cf4f0f8dc2d3a2a9386607d125bf00bfd1ddefa50', 'official_test': '901ce50208291bfc3b5753484a775890e65e8fed02ee2d87bd30a5da8e3479ec'}, 'checkpoint_path': '/home/lbin/rbf-independent-native-20261011/seed1337-input-1fbc7d3cef6f/checkpoint-166327b707434299bc0b09e09cb93b6f/training/final/checkpoint.json', 'checkpoint_sha256': '555933fe561286b8cfeeda138f55aa49cdd19f718ea1783c2ed7700497f8c18b', 'expected_train_rows': 801957}, {'seed': 2027, 'cache_root': '/home/lbin/rbf-independent-native-20261011/full-cache-seed2027-1857db08', 'pins': {'train': '0f2766512168afeade5371684c30b478022f7212d317f926490b016ffa19c7db', 'official_test': '88c4d428083adf316e62634412a5e7b608b045f3f546f7584a92249e243eefd4'}, 'checkpoint_path': '/home/lbin/rbf-independent-native-20261011/seed2027-input-282a208a5563/checkpoint-ab40ed422d2e485c9c638d83b20a11c5/training/final/checkpoint.json', 'checkpoint_sha256': '82b182de9a7791184bd1f751f2c86142918db9a83a75c891c9d0898fe4d93645', 'expected_train_rows': 789401}, {'seed': 3407, 'cache_root': '/home/lbin/rbf-independent-native-20261011/full-cache-seed3407-fa02f844', 'pins': {'train': 'deb967373507cf579f6c03c9a98023d7dcfd1ca424d5a37322b65a923721b4d8', 'official_test': '32c56e9abdad47a7bd699558ed40a574a73a8d957aa465a0aafa08494a249d80'}, 'checkpoint_path': '/home/lbin/rbf-independent-native-20261011/seed3407-input-1dee2f35c2bf/checkpoint-2a656949ec7c4b799a934aa2d47df3d2/training/final/checkpoint.json', 'checkpoint_sha256': '39b350311929cbf9cb6f924af88894d69a37233e14284e0d76222975cb7a92c3', 'expected_train_rows': 773396}]
results=[]
for case in CASES:
 ckpath=Path(case['checkpoint_path']);assert hashlib.sha256(ckpath.read_bytes()).hexdigest()==case['checkpoint_sha256'];ck=json.loads(ckpath.read_text())
 for split,pin in case['pins'].items():
  root=Path(case['cache_root'])/split;b=(root/'manifest.json').read_bytes();assert hashlib.sha256(b).hexdigest()==pin;manifest=json.loads(b);shared=set();detectors={}
  assert manifest['dataset']=='v2v4real' and manifest['split']==split and manifest['gt_in_cache'] is False
  assert len(manifest['sequences'])==(32 if split=='train' else 9)
  if split=='train':assert manifest['detection_count']==case['expected_train_rows']
  for e in manifest['frames']:
   x=root/e['metadata']['path'];assert x.resolve().is_relative_to(root.resolve()) and not x.is_symlink();b=x.read_bytes();assert hashlib.sha256(b).hexdigest()==e['metadata']['sha256'];m=json.loads(b)
   shared.add((m['feature_method'],m['feature_checkpoint_sha256'],m['calibration_sha256']));detectors.setdefault(m['side'],set()).add(m['detector_checkpoint_sha256'])
  assert len(shared)==1 and set(detectors)=={'vehicle-side','infrastructure-side'} and all(len(x)==1 for x in detectors.values())
  method,feature,calibration=next(iter(shared));identity=dict(feature_method=method,feature_checkpoint_sha256=feature,calibration_sha256=calibration,detector_checkpoint_sha256={k:next(iter(v)) for k,v in sorted(detectors.items())})
  assert identity==ck['frozen_cache_identity'],'checkpoint/full replay cache identity mismatch'
  results.append(dict(seed=case['seed'],split=split,manifest_sha256=pin,checkpoint_sha256=case['checkpoint_sha256'],metadata_count=len(manifest['frames']),sequences=len(manifest['sequences']),detections=manifest['detection_count'],frozen_cache_identity=identity,identity_matches=True))
print(json.dumps(dict(results=results,replay_executed=False,CUDA_enabled=False)))
