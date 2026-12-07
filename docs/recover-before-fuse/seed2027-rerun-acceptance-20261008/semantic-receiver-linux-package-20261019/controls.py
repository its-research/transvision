import sys,json,tempfile,hashlib,io,random,time,ast
from pathlib import Path
sys.path.insert(0,'/job')
import receive_input_bundle_candidate as old
import receive_semantic_input_bundle_candidate as new
rng=random.Random(1337);names=['a','a/b','a/b/c','x/y','x','../a','/a','a//b','a/./b','a\\b','.','']
def manifest(paths):return {'files':[dict(bundle_relative_path=n,bytes=1,sha256='0'*64) for n in paths],'total_bytes':len(paths)}
def outcome(fn,m):
 try:fn(m,1000);return 'accept'
 except ValueError:return 'reject'
count=0
for _ in range(1200):
 m=manifest(rng.choices(names,k=rng.randint(1,8)));assert outcome(old.entries,m)==outcome(new.entries,m);count+=1
for pair in [('a','a/b'),('a/b','a'),('a/b/c','a/b'),('a','a')]:
 assert outcome(new.entries,manifest(pair))=='reject';count+=1
for label,stream,good in [('valid',b'bytes',True),('short',b'byte',False),('corrupt',b'xxxxx',False),('trailing',b'bytesx',False)]:
 with tempfile.TemporaryDirectory() as tmp:
  m={'files':[dict(bundle_relative_path='a/b',bytes=5,sha256=hashlib.sha256(b'bytes').hexdigest())],'total_bytes':5}
  try:new.receive(io.BytesIO(stream),Path(tmp)/'bundle',m,max_bytes=1000);passed=True
  except ValueError:passed=False
  assert passed==good,label;count+=1
m=manifest(['frames/s'+str(i//100)+'/f'+str(i) for i in range(32692)]);start=time.monotonic();assert len(new.entries(m,100000))==32692
for name in ['receive','readback']:
 def fn(mod):return next(n for n in ast.parse(Path(mod.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
 assert ast.dump(fn(old),include_attributes=False)==ast.dump(fn(new),include_attributes=False)
result=dict(passed=count,large_manifest_files=32692,large_manifest_elapsed_seconds=time.monotonic()-start,receive_and_readback_AST_unchanged=True,real_semantic_database_audits=0,real_transfer=False)
Path('/output/controls.json').write_text(json.dumps(result))
