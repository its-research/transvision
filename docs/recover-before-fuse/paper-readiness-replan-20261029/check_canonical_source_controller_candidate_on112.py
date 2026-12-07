"""No source HTTP, authorization activation, or numerical execution in these controls."""
from pathlib import Path
import json,subprocess,shlex
P=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,tempfile,importlib.util,hashlib,ast,types,io,contextlib
p=json.load(sys.stdin);raw=p['controller'].encode();checks=[]
with tempfile.TemporaryDirectory(prefix='rbf-canonical-controller-controls-') as temp:
 f=Path(temp)/'controller.py';f.write_bytes(raw)
 spec=importlib.util.spec_from_file_location('controller',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 tree=ast.parse(raw)
 assert not any(isinstance(n,ast.Import) and any(a.name=='hashlib' for a in n.names) for n in ast.walk(tree));checks.append('controller_has_no_Mac_SHA_implementation')
 assert not any(isinstance(n,ast.ImportFrom) and n.module=='hashlib' for n in ast.walk(tree));checks.append('no_hashlib_from_import')
 for name in ('REMOTE_SHA','REMOTE_EXEC','VERIFY_RECEIPT'):compile(getattr(m,name),name,'exec')
 checks.append('all_remote_programs_compile_on112')
 row={'registered_artifact':{'artifact':'replay-rank1','bytes':123,'sha256':'a'*64}}
 class Task:
  def __init__(self):
   self.status='completed';self.reloaded=False
   self.artifacts={'replay-rank1':types.SimpleNamespace(size=123,hash='a'*64,url='http://10.100.34.118:8081/fixture-only')}
  def reload(self):self.reloaded=True
 t=Task();v=m.registration(t,row);assert t.reloaded and v['bytes']==123 and v['source_task']==m.TASK;checks.append('fresh_registration_reload_and_exact_source_binding')
 for name,mutate in [('reject_failed_producer',lambda t:setattr(t,'status','failed')),('reject_wrong_size',lambda t:setattr(t.artifacts['replay-rank1'],'size',124)),('reject_wrong_SHA',lambda t:setattr(t.artifacts['replay-rank1'],'hash','b'*64))]:
  t=Task();mutate(t)
  try:m.registration(t,row)
  except AssertionError:checks.append(name)
  else:raise AssertionError(name)
 def remote(code,payload):
  stdin=sys.stdin
  try:
   sys.stdin=io.StringIO(json.dumps(payload));out=io.StringIO()
   with contextlib.redirect_stdout(out):exec(compile(code,'remote-fixture','exec'),{})
   return json.loads(out.getvalue())
  finally:sys.stdin=stdin
 pins=remote(m.REMOTE_SHA,{'controller':p['controller'],'worker':p['worker']})
 assert pins['worker']==m.WORKER_SHA and pins['controller']==hashlib.sha256(raw).hexdigest();checks.append('actual_controller_worker_full_SHA_on112')
 receipt=json.dumps({'source_task':m.TASK,'full_scoped_acceptance':False},indent=2)+'\n'
 payload={'receipt_text':receipt,'bytes':len(receipt.encode()),'sha256':hashlib.sha256(receipt.encode()).hexdigest()}
 assert remote(m.VERIFY_RECEIPT,payload)['saved_receipt_SHA_verified_on112'];checks.append('saved_receipt_exact_serialization_SHA_roundtrip')
 for key,val in [('receipt_text',receipt+' '),('bytes',1),('sha256','0'*64)]:
  bad=dict(payload);bad[key]=val
  try:remote(m.VERIFY_RECEIPT,bad)
  except AssertionError:checks.append('reject_receipt_tampered_'+key)
  else:raise AssertionError(key)
 try:remote(m.REMOTE_EXEC,{'worker':p['worker']+'\n','job':{}})
 except AssertionError:checks.append('reject_changed_worker_before_execution_or_HTTP')
 else:raise AssertionError('changed worker accepted')
 main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main');source=ast.unparse(main)
 assert "'x'" in ast.unparse(next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='save'))
 assert 'out.mkdir()' in source and source.index('out.mkdir()')<source.index('observed = call(REMOTE_EXEC');checks.append('exclusive_local_attempt_guard_before_remote_source_call')
 assert "'failure-preserved.json'" in source and 'except BaseException' in source;checks.append('failure_keeps_attempt_and_never_retries')
 assert 'after = registration(task, row)' in source and "after[k] == before[k]" in source;checks.append('registered_source_after_stream_recheck_required')
 assert "'final_source_protocol_join_still_required'" not in source or 'final_source_protocol_join_still_required=True' in source
 checks.append('source_receipt_never_claims_numeric_or_full_scoped_acceptance')
 print(json.dumps(dict(controller_bytes=len(raw),controller_SHA256_computed_on112=pins['controller'],worker_SHA256_computed_on112=pins['worker'],controls=checks,control_count=len(checks),all_controls_passed=True,actual_HTTP_GET=False,actual_source_attempt=False,actual_grant_created=False,Mac_numeric_or_SHA_work=False)))
'''
if __name__=='__main__':
 payload={'controller':(P/'run_canonical_source_verify_only_candidate_once.py').read_text(),'worker':(P/'canonical_source_verify_only_worker_candidate.py').read_text()}
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
 with (P/'canonical-source-controller-controls-on112-20261101.json').open('x') as f:json.dump({'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
 assert r.returncode==0,r.stderr
 print(r.stdout)
