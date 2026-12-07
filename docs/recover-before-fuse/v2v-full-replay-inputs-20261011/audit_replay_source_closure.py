"""Conservative AST import inventory; not a transport/deployment authorization."""
import ast,json,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
queue=['tools.event_track_v2x.run_paper'];seen={};external=set();missing=set()
def path(name):
 p=ROOT/Path(*name.split('.'))
 for q in [p.with_suffix('.py'),p/'__init__.py']:
  if q.is_file():return q
 return None
def add(name,required=True):
 if not name:return
 if name.split('.')[0] not in {'transvision','tools'}:external.add(name);return
 p=path(name)
 if p is None:
  if required:missing.add(name)
  return
 if name not in seen:queue.append(name)
 for i in range(1,len(name.split('.'))):
  parent='.'.join(name.split('.')[:i]);p=path(parent)
  if p and parent not in seen:queue.append(parent)
while queue:
 name=queue.pop()
 if name in seen:continue
 p=path(name);assert p is not None
 seen[name]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p))
 package=name if p.name=='__init__.py' else name.rsplit('.',1)[0]
 for n in ast.walk(ast.parse(p.read_bytes())):
  if isinstance(n,ast.Import):
   for a in n.names:add(a.name)
  elif isinstance(n,ast.ImportFrom):
   base=importlib.util.resolve_name('.'*n.level+(n.module or ''),package) if n.level else n.module
   add(base)
   for a in n.names:
    if a.name!='*':add(base+'.'+a.name,False)
required=['transvision.models.event_track_v2x.paper_nominal_clock','transvision.models.event_track_v2x.paper_nominal_admission','transvision.models.event_track_v2x.paper_protocol','transvision.models.event_track_v2x.paper_evaluation_policy']
assert all(x in seen for x in required)
r=dict(entry='tools.event_track_v2x.run_paper',files=sorted(seen.values(),key=lambda x:x['path']),external_import_roots=sorted({x.split('.')[0] for x in external}),missing_required_local_modules=sorted(missing),conservative_static_closure_includes_optional_branches=True,dynamic_imports_not_proven=True,transport_authorized_by_this_audit=False,ready_to_deploy=False)
(OUT/'replay-source-closure.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(files=len(seen),missing=sorted(missing),required_nominal_and_protocol_dependencies_present=True,ready_to_deploy=False)))
