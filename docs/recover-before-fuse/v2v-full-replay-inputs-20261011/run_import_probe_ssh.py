import json,subprocess,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;m=json.loads((R/'import-probe-package.json').read_bytes())
script='''import os,sys,resource,json,hashlib,tarfile,importlib,traceback,datetime
from pathlib import Path,PurePosixPath
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.dont_write_bytecode=True
base=Path('/home/lbin/rbf-independent-native-20261011');archive=base/'import-probe-dbaf7325.tar';dest=base/'import-probe-dbaf7325'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==manifest['archive_sha256'];assert not dest.exists()
expected={x['path']:x for x in manifest['files']}
with tarfile.open(archive) as t:
 members=t.getmembers();assert len(members)==len(expected) and {m.name for m in members}==set(expected)
 for item in members:
  p=PurePosixPath(item.name);assert item.isfile() and not p.is_absolute() and '..' not in p.parts
  b=t.extractfile(item).read();assert len(b)==expected[item.name]['bytes'] and hashlib.sha256(b).hexdigest()==expected[item.name]['sha256']
 dest.mkdir()
 for item in members:
  p=dest/item.name;p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(t.extractfile(item).read())
sys.path.insert(0,str(base/'cpu312-torch241/site'));sys.path.insert(0,str(dest))
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=manifest['archive_sha256'],source_members=len(expected),imports=[],imports_passed=False,scientific_execution=False)
try:
 for name in manifest['import_roots']:importlib.import_module(name);result['imports'].append(name)
 from transvision.models.event_track_v2x.exclusive_paper_runtime import default_configuration
 c=default_configuration(allocation='bound');assert c['backend']=='exclusive_root_partition_regions_v1'
 import torch
 result.update(imports_passed=True,backend=c['backend'],torch_version=torch.__version__,cuda_available=torch.cuda.is_available(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
except Exception:result['exception']=traceback.format_exc()
for name,record in expected.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==record['sha256']
result['all_deployed_source_bytes_reverified']=True
(base/'import-probe-dbaf7325-receipt.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result),flush=True)
sys.exit(0 if result['imports_passed'] else 1)
'''
code='manifest='+repr(m)+'\n'+script
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=code,text=True,capture_output=True)
(R/'SSH112-import-probe-stdout.txt').write_text(p.stdout);(R/'SSH112-import-probe-stderr.txt').write_text(p.stderr)
receipt=dict(exit_code=p.returncode,stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest(),remote_script_sha256=hashlib.sha256(code.encode()).hexdigest(),result=json.loads(p.stdout) if p.stdout.strip() else None)
(R/'SSH112-import-probe-result.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));raise SystemExit(p.returncode)
