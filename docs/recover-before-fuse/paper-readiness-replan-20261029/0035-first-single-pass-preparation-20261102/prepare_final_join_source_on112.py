"""Prepare terminal-only join source on112; never execute it before terminal collection."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent
P=H.parent
REMOTE=r'''
from pathlib import Path
import ast,base64,hashlib,json,datetime,sys
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0035-canonical-source-gate-preparation-20261102')
original=base64.b64decode(p['original'],validate=True);assert hashlib.sha256(original).hexdigest()=='34f61669fd02fc891d24ef03dd67985bc7a87e117e494927f46119abe995eec0'
text=original.decode();tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_gates');old=ast.get_source_segment(text,node)
source=(root/'source0035_gates.py').read_bytes();assert hashlib.sha256(source).hexdigest()=='cf98eb2f088b3ff52e653636249ce5eb2c84b017489b82070e4255a3d924019e'
newtree=ast.parse(source);newnode=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name=='source_gates');replacement=ast.get_source_segment(source.decode(),newnode)
text=text.replace(old,replacement)
changes=[('0025','0035'),('fd566213db313da4780a3ae5813778d7a744e55bece66f7b042bfcfa32531119','ddc60b7d45f9fa3ac571a01d903dd23fad55f3c19f9a61e8ac015e2ab8ffbb56'),('2026-11-01T12:56:46.067819051Z','2026-11-01T20:49:04.37120412Z'),('bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb','68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d'),('7bc260d5eaa36285569c9c6c28711ffdb8e04bec594b398daffcbba711c83530','122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'),('/home/lbin/rbf-original1337-first0035-cache-numeric-20261030-transport-repair-20261101','/home/lbin/rbf-original1337-first0035-cache-numeric-20261031'),('verify-only-rank3-first','verify-only-rank1-first'),("attempt['rank'] == 3","attempt['rank'] == 1"),('bcfecfe07dddb1cdc0360d343bfa7de604f109980a2fad2c0c00740f828b0a54','1c1306c3229aea7c2ee30e43b38433c023b4e3464205a345f324169ef7c3c2cb'),('c690636dd87f4b24e6e4247e744722aeade85fc4f5f33b5e96f5bb8436dab0e6','aabe028532fff7d0d05247232456c261b8e37059d3e212955827b755f9cc05a8'),("assert report['numeric']['targets']['labels'] == 147959","labels = report['numeric']['targets']['labels']\n    assert type(labels) is int and labels > 0"),('events=172, labels=147959, factor_rows=3936','events=117, labels=labels, factor_rows=2119')]
# The source gate is already 0035; replacement list updates all remaining frozen attempt identities.
for a,b in changes:
 assert a in text,a;text=text.replace(a,b)
compile(text,'join0035_canonical_source_receipt_remote.py','exec');final=ast.parse(text)
# Retain all original join statements after exact attempt identity/source pin substitutions;
# only the label count comes from the strict full original report reader rather than another sequence.
fn=next(n for n in final.body if isinstance(n,ast.FunctionDef) and n.name=='join')
restored_join=ast.get_source_segment(text,fn)
for a,b in reversed(changes):restored_join=restored_join.replace(b,a)
original_join=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='join')
assert ast.dump(ast.parse(restored_join),include_attributes=False)==ast.dump(ast.parse(ast.get_source_segment(original.decode(),original_join)),include_attributes=False)
assert text.count('inventory.collect(')==1 and text.count('batch.admit_batch_source(')==1
assert "fresh['numeric_report_check']['original_numeric_report_conditions_passed'] is True" in text
assert "saved['files'] ==" in text and 'numeric_or_model_reexecuted=False' in text
assert "attempt['rank'] == 1" in text and 'rbf0035-terminal-collector-' in text
path=root/'join0035_canonical_source_receipt_remote.py';path.write_text(text)
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),source_SHA256=hashlib.sha256(text.encode()).hexdigest(),source_gate_SHA256=hashlib.sha256(source).hexdigest(),original_inventory_SHA256='1c1306c3229aea7c2ee30e43b38433c023b4e3464205a345f324169ef7c3c2cb',original_report_reader_SHA256='eddbc21afe17b2cd1856a8527a65b1b54a94352834eeb7bf9400feeab45e0332',original_batch_source_SHA256='aabe028532fff7d0d05247232456c261b8e37059d3e212955827b755f9cc05a8',original_terminal_collection_required=True,actual_numeric_labels_read_from_strict_original_full_report=True,events=117,factor_rows=2119,final_join_executed=False,cohort_index_advanced=False,numeric_or_model_reexecuted=False,prepared_only_not_qualified=True)
(root/'final-join-source-preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(proof=proof,source=base64.b64encode(text.encode()).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(dict(original=base64.b64encode((P/'join0025_canonical_source_receipt_remote.py').read_bytes()).decode())),text=True,capture_output=True,timeout=45)
with (H/'final-join-source-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,stdout=r.stdout),f,indent=2)
assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
with (H/'join0035_canonical_source_receipt_remote.py').open('xb') as f:f.write(base64.b64decode(v['source'],validate=True))
with (H/'final-join-source-preparation-on112.json').open('x') as f:json.dump(v['proof'],f,indent=2)
print(json.dumps(v['proof']))
