"""Transport candidate and real parameter representation; no Mac controls/SHA."""
from pathlib import Path
from clearml import Task
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent
REMOTE=r'''
import json,sys,base64,hashlib,tempfile,pathlib,types,os,copy,ast
p=json.load(sys.stdin)
with tempfile.TemporaryDirectory(prefix='rbf-storage-key-control-') as td:
 root=pathlib.Path(td)
 for n,b in p['files'].items():(root/n).write_bytes(base64.b64decode(b,validate=True))
 source=(root/'remote_capacity_probe_dispatch_once.py').read_bytes()
 compile(source,str(root/'remote_capacity_probe_dispatch_once.py'),'exec')
 ns={'__file__':str(root/'remote_capacity_probe_dispatch_once.py'),'__name__':'candidate_import_only'}
 exec(compile(source,str(root/'remote_capacity_probe_dispatch_once.py'),'exec'),ns)
 generated=ns['source']();compile(generated,'probe.py','exec')
 assert set(p['actual_parameters'])=={'General/authorization_json'}
 real=json.loads(p['actual_parameters']['General/authorization_json'])
 assert real['approved'] is True and real['scope']=='ubuntu26-2_readonly_storage_capacity_once'
 cases=[('real_prefixed_key',real,False),('approval_false',dict(real,approved=False),True),('human_reply_false',dict(real,direct_human_reply_received=False),True),('wrong_scope',dict(real,scope='wrong'),True),('wrong_count',dict(real,execution_count=2),True),('automatic_retry',dict(real,automatic_retry=True),True),('unprefixed_key',real,True),('wrong_destination',real,True)]
 results=[]
 for name,grant,reject in cases:
  seen=[]
  class FakeTask:
   id='control-no-remote-task'
   def get_parameters(self):return {('authorization_json' if name=='unprefixed_key' else 'General/authorization_json'):json.dumps(grant)}
   def get_output_destination(self):return 'http://wrong.invalid' if name=='wrong_destination' else 'http://10.100.34.118:8081'
   def upload_artifact(self,*a,**kw):seen.append('upload');return True
   def close(self):seen.append('close')
  fake=types.ModuleType('clearml');fake.Task=types.SimpleNamespace(init=lambda **kw:FakeTask());prior=sys.modules.get('clearml');sys.modules['clearml']=fake
  # Retain the complete generated probe, substituting only OS observation for a
  # synthetic fixture. No production Task, source payload or resource mutation.
  tree=ast.parse(generated)
  observe=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='observe')
  observe.body=ast.parse("return {'available_bytes': 0, 'byte_capacity_only': True}").body
  old=os.getcwd();os.chdir(root)
  try:
   failed=False
   try:exec(compile(ast.fix_missing_locations(tree),'generated-probe-control.py','exec'),{'__name__':'control'})
   except (AssertionError,KeyError):failed=True
   assert failed is reject,(name,failed,reject)
   if reject:assert seen==[]
   else:
    assert seen==['upload','close']
    report=(root/'readonly-byte-capacity.json').read_bytes()
    json.loads(report)
   results.append(dict(case=name,expected_rejection=reject,passed=True))
  finally:
   os.chdir(old)
   if prior is None:sys.modules.pop('clearml',None)
   else:sys.modules['clearml']=prior
 out=dict(controls=results,probe_SHA256=hashlib.sha256(generated.encode()).hexdigest(),dispatcher_SHA256=hashlib.sha256(source).hexdigest(),original_actual_task_parameter_keys=list(p['actual_parameters']),original_failed_task_unmodified=True,new_task_created=False,publication_or_numeric_or_model=False,new_retry_authorized=False,automatic_retry=False)
 b=(json.dumps(out,indent=2)+'\n').encode();print(json.dumps(dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode())))
'''
t=Task.get_task(task_id='c560d79d505341b5b969b04c621b4086');t.reload();assert str(t.status)=='failed'
p=dict(files={n:base64.b64encode((D/n).read_bytes()).decode() for n in ['remote_capacity_probe_dispatch_once.py','remote_storage_admission_readonly.py']},actual_parameters=t.get_parameters())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True,timeout=45)
with (D/'software-control-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,new_retry_authorized=False),f,indent=2)
assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
with (D/'software-controls-on112.json').open('xb') as f:f.write(base64.b64decode(d['data'],validate=True))
print(json.dumps({k:v for k,v in d.items() if k!='data'}))
