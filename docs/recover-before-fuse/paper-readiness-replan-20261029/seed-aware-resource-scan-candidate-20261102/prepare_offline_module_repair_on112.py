"""Prepare cached public dependency wheels and an isolated import repair; no install."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent;B=Path('/Volumes/Data/test/recover-before-fuse/V2V-A100-scorer-runtime-wheels-20261021')
names=['cryptography-46.0.3-cp311-abi3-manylinux_2_28_x86_64.whl','cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl','pycparser-3.0-py3-none-any.whl','cryptography-official-release.json','cffi-official-release.json','pycparser-official-release.json']
code=r'''
from pathlib import Path
import sys,json,base64,hashlib,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-seed-resource-scan-offline-module-repair-preparation-20261102');root.mkdir(exist_ok=False);wheelhouse=root/'wheelhouse';wheelhouse.mkdir();rows=[]
for name,value in p.items():
 assert Path(name).name==name;b=base64.b64decode(value,validate=True)
 with (wheelhouse/name).open('xb') as f:f.write(b)
for name in p:
 if not name.endswith('.whl'):continue
 package=name.split('-')[0];meta=json.loads((wheelhouse/(package+'-official-release.json')).read_bytes());matches=[x for x in meta['urls'] if x['filename']==name];assert len(matches)==1;expected=matches[0];b=(wheelhouse/name).read_bytes();actual=hashlib.sha256(b).hexdigest();assert actual==expected['digests']['sha256'] and len(b)==expected['size']
 rows.append(dict(name=name,package=package,version=meta['info']['version'],bytes=len(b),sha256=actual,official_snapshot_url=expected['url'],source='existing 20261021 cached PyPI release snapshot; not a new online claim'))
lock='\n'.join('/wheelhouse/'+x['name']+' --hash=sha256:'+x['sha256'] for x in rows)+'\n';(wheelhouse/'requirements.lock').write_text(lock)
report=dict(at=datetime.datetime.now().astimezone().isoformat(),cached_public_dependency_wheels=rows,requirements_lock_SHA256=hashlib.sha256(lock.encode()).hexdigest(),numerical_wheels_not_reinstalled=True,model_or_data_not_staged=True,actual_install_started=False,actual_import_retry_started=False,existing_image_or_environment_modified=False)
(root/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps({n:base64.b64encode((B/n).read_bytes()).decode() for n in names}),capture_output=True,text=True,timeout=30);(H/'offline-module-repair-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;(H/'offline-module-repair-preparation.json').write_text(r.stdout+'\n');print(r.stdout)
