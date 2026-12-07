"""Derive and compile the next Linux index controller; execute no index."""
from pathlib import Path
import base64,json,shlex,subprocess
HERE=Path(__file__).absolute().parent
REMOTE=r'''
import ast,base64,hashlib,json,sys
from pathlib import Path
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='6a21960f543f3900d6668275f9e6b8ec9aef057ff3a6c62e5cea10e8a59d5313'
text=raw.decode().replace('0035','0050')
changes={
 'rbf0025-canonical-index-execute-index-once-20261102':'rbf0035-index18-original-checked-prior-20261102',
 "len(old['Mounts'])==5":"len(old['Mounts'])==8",
 'rbf0050-canonical-source-gate-preparation-20261102':'rbf0050-canonical-source-join-db-binding-fix-preparation-20261102',
 'rbf0050-index18-execution-20261102':'rbf0050-index19-execution-20261102',
 'rbf0050-index18-original-checked-prior-20261102':'rbf0050-index19-original-checked-prior-20261102',
 'rbf0050-index18-fresh-process-readback-20261102':'rbf0050-index19-fresh-process-readback-20261102',
 '6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460':'4f82bed6772a22ae9c8030525e574caf902e5787e6762de33a3f254158db87ee',
 'a44efdd82407c4ec3265e548f52142b2979f2aa5cd29376b4401d3eb810eaee1':'bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd',
 'join0050_canonical_source_receipt_remote.py':'join0050_canonical_source_receipt_db_binding_fix.py',
 'eighteen-targets-eighteen-factors':'nineteen-targets-nineteen-factors',
 'len(complete)==18':'len(complete)==19',
 "value['full_scoped_qualified_sequences']==18":"value['full_scoped_qualified_sequences']==19",
 "value['factor_qualified_sequences']==18":"value['factor_qualified_sequences']==19",
 '2345':'2514','56746':'60641',
 'original_checked_prior_passed_on_new18':'original_checked_prior_passed_on_new19',
 'prior17_unchanged=True':'prior18_unchanged=True',
 'complete_sequences=18':'complete_sequences=19','remaining_sequences=28':'remaining_sequences=27'}
for old,new in changes.items():
 assert old in text,old
 text=text.replace(old,new)
tree=ast.parse(text);compile(tree,'control_index19_after_final_join_once.py','exec')
remote=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets))
rt=ast.parse(remote);compile(rt,'remote_index19_controller','exec')
for node in rt.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('execute','readback') for t in node.targets):
  compile(ast.literal_eval(node.value),'nested_index19_process','exec')
checks=['if not proof.is_file()',"root.mkdir(exist_ok=False)","original.checked_prior(index,sha)",
 'prior18_unchanged=True',"len(complete)==19",'remaining_sequences=27',
 "if seq!='0050':assert before[seq]==after[seq]",'len(old[\'Mounts\'])==8',
 "PROOF_SHA=sys.argv[1]",'hashlib.sha256(proof.read_bytes()).hexdigest()==p[\'proof_sha256\']']
for check in checks:assert check in text,check
assert "if not receipt.is_file()" in text
root=Path('/home/lbin/rbf0050-index19-source-preparation-20261102');root.mkdir(exist_ok=True)
dest=root/'control_index19_after_final_join_once.py';body=text.encode()
if dest.exists():assert dest.read_bytes()==body
else:dest.write_bytes(body)
proof=dict(bytes=len(body),SHA256=hashlib.sha256(body).hexdigest(),original_controller_SHA256=hashlib.sha256(raw).hexdigest(),
 checks=checks,nested_sources_compile=True,actual_index_written=False,original18_mounts_retained_readonly=True,
 completed0050_source_join_and_saved_SHA_required=True,numeric_or_model_executed=False)
print(json.dumps(dict(source=base64.b64encode(body).decode(),proof=proof)))
'''
def main():
    old=HERE.parent/'0035-first-single-pass-preparation-20261102/control_index18_after_final_join_once.py'
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(dict(source=base64.b64encode(old.read_bytes()).decode())),capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    v=json.loads(r.stdout)
    with (HERE/'control_index19_after_final_join_once.py').open('xb') as f:f.write(base64.b64decode(v['source'],validate=True))
    with (HERE/'index19-controller-preparation-on112.json').open('x') as f:json.dump(v['proof'],f,indent=2)
    print(json.dumps(v['proof']))
if __name__=='__main__':main()
