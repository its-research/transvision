"""Read complete downloaded wheels and lock identities; do not install."""
import hashlib,json,zipfile,email,datetime
from pathlib import Path
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.requirements import Requirement
R=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse/artifacts/ssh112-cuda312-environment-20261011')
expected={'torch':'2.4.1'}
for file in ('CUDA312-binary-requirements.txt','CUDA312-transitive-requirements.txt'):
 for line in (R/file).read_text().splitlines():
  req=Requirement(line);expected[canonicalize_name(req.name)]=str(req.specifier)[2:]
rows={}
for p in sorted([*B.glob('wheels/*.whl'),*B.glob('transitive/*.whl')]):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 with zipfile.ZipFile(p) as z:
  metadata=[n for n in z.namelist() if n.endswith('.dist-info/METADATA')];assert len(metadata)==1
  m=email.message_from_bytes(z.read(metadata[0]));name=canonicalize_name(m['Name']);assert name not in rows
  assert name in expected and m['Version']==expected[name]
  assert all(not Path(i.filename).is_absolute() and '..' not in Path(i.filename).parts for i in z.infolist())
  rows[name]=dict(path=str(p),version=m['Version'],bytes=p.stat().st_size,sha256=h.hexdigest(),expanded_bytes=sum(i.file_size for i in z.infolist()),requires=m.get_all('Requires-Dist',[]))
assert set(rows)==set(expected),sorted(set(expected)-set(rows))
assert rows['torch']['sha256']==json.loads((R/'CUDA312-torch-wheel.json').read_text())['sha256']
out=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),wheels=rows,total_bytes=sum(r['bytes'] for r in rows.values()),expanded_bytes=sum(r['expanded_bytes'] for r in rows.values()),all_expected_binary_versions_present=True,general_python_dependencies_separately_required=True,installed=False,runtime_qualified=False)
(R/'CUDA312-binary-wheelhouse.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='wheels'}))
