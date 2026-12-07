"""Prepare the condition-amendment candidate, never stream original payloads."""
from pathlib import Path
import subprocess,shlex,json,base64
D=Path(__file__).absolute().parent;P=D.parent
remote=r'''
from pathlib import Path
import sys,json,hashlib,base64,types,ast,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-0010-source7-composite-condition-candidate-20261101');assert not root.exists();root.mkdir()
helper=base64.b64decode(p['condition'],validate=True);compile(helper,'composite_condition.py','exec');(root/'composite_condition.py').write_bytes(helper)
module=types.ModuleType('composite_condition');exec(compile(helper,'composite_condition.py','exec'),module.__dict__);condition=module.prove()
old=base64.b64decode(p['original_entry'],validate=True);assert hashlib.sha256(old).hexdigest()=='396549747aad3e94a5e8229e6fa91bf5d798dfb4cabaf5e231cba6bb5d32f624'
tree=ast.parse(old);original=ast.parse(old)
for node in tree.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HERE' for t in node.targets):node.value=ast.parse('Path(__file__).absolute().parent.parent',mode='eval').body
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CHECK' for t in node.targets):
  text=node.value.value;assert text.count("state['ExitCode']==0")==1;text=text.replace("state['ExitCode']==0","state['ExitCode']==1")
  marker="print(json.dumps({'state':state,'CID':cid,'source_preparation_SHA_passed':True,'helper_SHA_passed':True,'fresh_resources':resources}))"
  assert text.count(marker)==1
  extra="\ncondition_source="+repr(helper.decode())+"\nassert hashlib.sha256(condition_source.encode()).hexdigest()=="+repr(hashlib.sha256(helper).hexdigest())+"\nns={'__name__':'read_only_composite_source_condition'}\nexec(compile(condition_source,'composite_condition.py','exec'),ns)\ncondition=ns['prove']()\nassert not subprocess.check_output(['docker','ps','-q'],text=True).split(),'Hold until active112 containers finish'\nprint(json.dumps({'state':state,'CID':cid,'original_attempt_still_failed':True,'six_plus_factor_repair_condition':condition,'source_preparation_SHA_passed':True,'helper_SHA_passed':True,'fresh_resources':resources}))"
  node.value=ast.Constant(text.replace(marker,extra))
 if isinstance(node,ast.FunctionDef) and node.name=='validate_grant':
  extra=ast.parse("""assert grant['condition_amendment']=='original_failed_six_checks_plus_completed_factor_repair'
assert grant['original_container_expected_exit_code']==1
assert grant['factor_repair_report_sha256']=='b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b'
assert grant['requires_original0010_successful_exit'] is False
assert grant['old_source7_once_slot_reused'] is True
assert grant['six_oracles_reexecuted'] is False
""").body
  node.body.extend(extra)
 if isinstance(node,ast.FunctionDef) and node.name=='main':
  for sub in ast.walk(node):
   if isinstance(sub,ast.keyword) and sub.arg=='successful_original_container':sub.arg='source_condition_and_failed_plus_repair_evidence'
ast.fix_missing_locations(tree);new=(ast.unparse(tree)+'\n').encode();compile(new,'stream0010_composite_source_SHA_once.py','exec')
def fn(t,n):return next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
for n in ['identity','ssh']:assert ast.dump(fn(tree,n),include_attributes=False)==ast.dump(fn(original,n),include_attributes=False)
# The complete original transport loop, byte/EOF checks and exception preservation remain unchanged.
oldmain=fn(original,'main');newmain=fn(tree,'main')
for sub in ast.walk(newmain):
 if isinstance(sub,ast.keyword) and sub.arg=='source_condition_and_failed_plus_repair_evidence':sub.arg='successful_original_container'
assert ast.dump(oldmain,include_attributes=False)==ast.dump(newmain,include_attributes=False)
for sub in ast.walk(newmain):
 if isinstance(sub,ast.keyword) and sub.arg=='successful_original_container':sub.arg='source_condition_and_failed_plus_repair_evidence'
(root/'stream0010_composite_source_SHA_once.py').write_bytes(new)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),condition=condition,condition_helper_sha256=hashlib.sha256(helper).hexdigest(),entry_sha256=hashlib.sha256(new).hexdigest(),entry_bytes=len(new),original_transport_loop_source_identity_SHA_EOF_and_failure_handling_AST_preserved=True,original_once_directory_shared=True,source_payload_transferred=False,full_sequence_qualified=False,condition_amendment_specific_reply_received=False,entry_source_base64=base64.b64encode(new).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(condition=base64.b64encode((D/'composite_condition.py').read_bytes()).decode(),original_entry=base64.b64encode((P/'stream0010_parser_source_SHA_via112_once.py').read_bytes()).decode())),capture_output=True,text=True,timeout=45)
with (D/'preparation-and-original-condition-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'stream0010_composite_source_SHA_once.py').open('xb') as f:f.write(base64.b64decode(result.pop('entry_source_base64'),validate=True))
with (D/'source-condition-and-entry-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
