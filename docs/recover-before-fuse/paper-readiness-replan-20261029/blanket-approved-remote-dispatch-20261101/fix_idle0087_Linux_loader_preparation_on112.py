from pathlib import Path
import json,subprocess,shlex
D=Path(__file__).absolute().parent
code=r'''
from pathlib import Path
import json,hashlib,ast,datetime
root=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102');p=json.loads((root/'preparation.json').read_bytes());folder=Path(p['namespace'])/Path(p['logical_folder']).relative_to('/Volumes/Data/test/recover-before-fuse');assert json.loads((root/'source-preflight-result.json').read_bytes())['exit']==1
assert not (root/'loader-fixed-preparation.json').exists();entry=folder/'compare_once.py';before=entry.read_text();assert hashlib.sha256(before.encode()).hexdigest()==p['entry_SHA256']
after=before.replace('import traceback\n','import traceback\nimport scipy.linalg  # Explicit Linux BLAS dependency loader, identical in both fresh arms.\n');assert before!=after
old,new=ast.parse(before),ast.parse(after)
for n in old.body:
 if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
  other=next(v for v in new.body if isinstance(v,type(n)) and v.name==n.name);assert ast.dump(n,include_attributes=False)==ast.dump(other,include_attributes=False)
(folder/'compare_once.pre-loader-fix.py').write_text(before);entry.write_text(after)
reader=folder/'independent_readback.py';old_reader=reader.read_text();assert hashlib.sha256(old_reader.encode()).hexdigest()==p['reader_SHA256'];(folder/'independent_readback.pre-loader-fix.py').write_text(old_reader)
new_SHA=hashlib.sha256(after.encode()).hexdigest();new_reader=old_reader.replace(p['entry_SHA256'],new_SHA);reader.write_text(new_reader)
grant=folder/'direct-human-full0087-idle-wait-once.json';g=json.loads(grant.read_bytes());(folder/'direct-human-full0087-idle-wait-once.pre-loader-fix.json').write_text(json.dumps(g,indent=2)+'\n');g['entry_sha256']=new_SHA;g['numeric_execution_count_used']=0;g['Linux_dependency_loader_only_fixed']=True;grant.write_text(json.dumps(g,indent=2)+'\n')
p.update(entry_SHA256=new_SHA,reader_SHA256=hashlib.sha256(new_reader.encode()).hexdigest(),all_scientific_functions_full_AST_unchanged_by_loader_fix=True,only_scipy_import_added_for_actual_registered_Linux_DSO_dependencies=True,numeric_attempt_consumed=False,at=datetime.datetime.now().astimezone().isoformat());(root/'loader-fixed-preparation.json').write_text(json.dumps(p,indent=2)+'\n');print(json.dumps(p))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],text=True,capture_output=True,timeout=60)
with (D/'idle0087-Linux-loader-preparation-fix-20261102.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
print(r.stdout)
