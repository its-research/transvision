import ast,importlib.util,json,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];R=Path(__file__).resolve().parent
roots=['transvision.models.event_track_v2x.'+x for x in ['exclusive_paper_runtime','forest_training_checkpoint','paper_native_cache','paper_nominal_admission','paper_decision','persistent_forest','persistent_component_tracking']]
queue=roots[:];found={}
class Imports(ast.NodeVisitor):
 def __init__(self):self.nodes=[]
 def visit_Import(self,n):self.nodes.append(n)
 def visit_ImportFrom(self,n):self.nodes.append(n)
 def visit_FunctionDef(self,n):pass
 def visit_AsyncFunctionDef(self,n):pass
 def visit_Lambda(self,n):pass
def path(n):
 p=ROOT/Path(*n.split('.'))
 for q in (p.with_suffix('.py'),p/'__init__.py'):
  if q.is_file():return q
def add(n):
 if n and n.split('.')[0] in ('transvision','tools') and path(n) and n not in found:queue.append(n)
while queue:
 n=queue.pop()
 if n in found:continue
 p=path(n);found[n]=p
 for i in range(1,len(n.split('.'))):add('.'.join(n.split('.')[:i]))
 v=Imports();v.visit(ast.parse(p.read_bytes()));package=n if p.name=='__init__.py' else n.rsplit('.',1)[0]
 for node in v.nodes:
  if isinstance(node,ast.Import):
   for x in node.names:add(x.name)
  else:
   base=importlib.util.resolve_name('.'*node.level+(node.module or ''),package) if node.level else node.module
   add(base)
   for x in node.names:add(base+'.'+x.name)
files=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(found.values())]
gate=json.loads((R/'V2V-SSH112-source-authorization-gate.json').read_bytes())
for x in gate['members']:
 p=Path(x['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
assert not any('cuda' in x['path'].lower() for x in files)
archive=Path('/private/tmp/rbf-v2v-import-probe-20261011.tar')
with tarfile.open(archive,'x') as t:
 for x in files:t.add(ROOT/x['path'],arcname=x['path'],recursive=False)
manifest=dict(files=files,import_roots=roots,archive_path=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),scope='Original module-level imports only; not full runtime closure',explicit_user_authorization='批准原字节源码部署和依赖核验',scientific_execution=False)
(R/'import-probe-package.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(dict(files=len(files),archive_bytes=archive.stat().st_size,sha256=manifest['archive_sha256'])))
