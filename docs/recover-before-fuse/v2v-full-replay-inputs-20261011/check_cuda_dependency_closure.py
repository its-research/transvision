import json,datetime
from pathlib import Path
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.utils import canonicalize_name
R=Path(__file__).resolve().parent
binary=json.loads((R/'CUDA312-binary-wheelhouse.json').read_text())['wheels']
general=json.loads((R/'SSH112-general-wheel-metadata.json').read_text())
prior=json.loads((R.parent/'v2v-native-training-3090-dependency-candidate-20261011/CPU-torch312-wheelhouse.json').read_text())['wheels']
all_rows=dict(binary)
for row in general:
 old=prior[Path(row['path']).name];assert row['bytes']==old['bytes'] and row['sha256']==old['sha256']
 assert not row['requires_python'] or SpecifierSet(row['requires_python']).contains('3.12.3')
 name=canonicalize_name(row['name']);assert name not in all_rows;all_rows[name]=row
assert len(all_rows)==26
checks=[]
env={'python_version':'3.12','python_full_version':'3.12.3','sys_platform':'linux','platform_system':'Linux','platform_machine':'x86_64','implementation_name':'cpython','platform_python_implementation':'CPython','extra':''}
for name,row in all_rows.items():
 for text in row['requires']:
  req=Requirement(text)
  if req.marker and not req.marker.evaluate(env):continue
  target=canonicalize_name(req.name);assert target in all_rows,(name,target)
  assert req.specifier.contains(all_rows[target]['version']),(name,text,all_rows[target]['version'])
  checks.append(dict(source=name,requirement=text,target_version=all_rows[target]['version']))
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),python='3.12.3',platform='Linux x86_64',wheels=all_rows,dependency_checks=checks,complete_dependency_closure=True,total_expanded_bytes=sum(r['expanded_bytes'] for r in all_rows.values()),installed=False,runtime_qualified=False)
(R/'CUDA312-complete-environment-lock.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'packages':len(all_rows),'dependency_edges':len(checks),'expanded_bytes':result['total_expanded_bytes']}))
