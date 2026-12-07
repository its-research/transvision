"""Software-only real0022 contract binding; no stage/numeric/source GET slot used."""
from pathlib import Path
import base64,json,shlex,subprocess
P=Path(__file__).absolute().parent
REMOTE=r'''
import base64,copy,hashlib,importlib.util,json,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-rank1-source-gate-specialization-controls-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['module'],validate=True);compile(raw,'rank1_source_gate_specialization.py','exec')
path=root/'rank1_source_gate_specialization.py';path.write_bytes(raw)
spec=importlib.util.spec_from_file_location('rank1_specialization_source_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
source=Path('/home/lbin/rbf0050-canonical-source-join-db-binding-fix-preparation-20261102/join0050_canonical_source_receipt.py').read_bytes()
contract=base64.b64decode(p['contract'],validate=True)
pin='daec72983aa3f344a3beb367ebd4133ecd762e28f35ab044801a627848af3323'
function,proof=m.specialize(source,contract,pin)
assert callable(function) and proof['sequence']=='0022'
assert proof['original_database_SHA256']=='b5c047a9eb1709466ab36235d1bbc70e12c790598399735905a83734c560983a'
assert proof['original_group_sequences']==['0022','0035','0050','0068','0082']
passed=[]
for key,value in [('sequence_id','0000'),('seed',3407),('task_id','other'),('artifact','replay-rank2')]:
 bad=json.loads(contract);bad[key]=value;b=json.dumps(bad).encode()
 try:m.specialize(source,b,hashlib.sha256(b).hexdigest())
 except (AssertionError,KeyError):passed.append(key)
 else:raise AssertionError('accepted '+key)
for key in ('sha256','archive_member'):
 bad=json.loads(contract);bad['original_database'][key]='wrong';b=json.dumps(bad).encode()
 try:m.specialize(source,b,hashlib.sha256(b).hexdigest())
 except (AssertionError,KeyError):passed.append('original_database.'+key)
 else:raise AssertionError('accepted altered database '+key)
for name,body,lock in [('contract_SHA',contract,'0'*64),('source_SHA',contract,pin)]:
 try:m.specialize(source+b'\n' if name=='source_SHA' else source,body,lock)
 except AssertionError:passed.append(name)
 else:raise AssertionError(name)
result=dict(module_SHA256=hashlib.sha256(raw).hexdigest(),real0022_contract_specialization=proof,
 negative_controls=passed,negative_controls_passed=len(passed),
 original_source_group_list_and_unmodified_predicates_preserved=True,
 actual_source_gate_receipt_execution=False,original_payload_source_GETs=0,
 numeric_model_or_stage_attempts=0,actual_sequence_qualification=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    contract=P/'teacher1337-rank1-portable-full-entry-preparation-20261031/sequence0022/first0022-complete-cache-candidate-contract.json'
    p=dict(module=base64.b64encode((P/'rank1_source_gate_specialization.py').read_bytes()).decode(),
        contract=base64.b64encode(contract.read_bytes()).decode())
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
    with (P/'rank1-source-gate-specialization-execution-20261102.json').open('x') as f:
        json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (P/'rank1-source-gate-specialization-controls-on112-20261102.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
