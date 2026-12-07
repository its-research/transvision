"""Prepare the next source/report join on Linux; do not execute the join."""
from pathlib import Path
import base64
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
OLD = HERE.parent / '0035-first-single-pass-preparation-20261102/join0035_metadata_root_fix.py'
REMOTE = r'''
from pathlib import Path
import ast,base64,hashlib,inspect,json,sys
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True)
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(raw)=='9f61b59afb95ffd5ac53adc7c703c01e062f7d3e480234fe3ae3f578b13b7784'
source=raw.decode();updated=source.replace('0035','0050')
updated=updated.replace("['0022', '0050', '0050', '0068', '0082']", "['0022', '0035', '0050', '0068', '0082']")
changes={
 'ddc60b7d45f9fa3ac571a01d903dd23fad55f3c19f9a61e8ac015e2ab8ffbb56':'226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1',
 '2026-11-01T20:49:04.37120412Z':'2026-11-02T02:05:14.816563216Z',
 '68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d':'9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4',
 '1c1306c3229aea7c2ee30e43b38433c023b4e3464205a345f324169ef7c3c2cb':'8236ede3c190993b889d7fac1601e580494550608add066a2e411ae3ca842b30',
 'events=117':'events=169','factor_rows=2119':'factor_rows=3895',
 'b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118':'d0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae'}
for old,new in changes.items():
 assert updated.count(old)==1,(old,updated.count(old))
 updated=updated.replace(old,new)
assert "admit_batch_source(docs['source_preparation'], docs['source_terminal'], contract, ROOT)" in updated
assert "['0022', '0035', '0050', '0068', '0082']" in updated
compile(updated,'join0050_canonical_source_receipt.py','exec')
# Reverse every intended difference to prove all remaining statements unchanged.
reverse=updated
for old,new in reversed(list(changes.items())):
 assert reverse.count(new)==1
 reverse=reverse.replace(new,old)
reverse=reverse.replace('0050','0035').replace("['0022', '0035', '0035', '0068', '0082']", "['0022', '0035', '0050', '0068', '0082']")
assert reverse==source
root=Path('/home/lbin/rbf-original1337-first0050-cache-numeric-20261031')
assert sha((root/'first0050-complete-cache-candidate-contract.json').read_bytes())==changes['68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d']
batch=(root/'runtime/batch_source_admission.py').read_bytes()
assert sha(batch)=='aabe028532fff7d0d05247232456c261b8e37059d3e212955827b755f9cc05a8'
tree=ast.parse(batch);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='admit_batch_source')
assert [n.arg for n in fn.args.args]==['source','terminal','contract','metadata_root']
original_files=json.loads((root/'first0050-complete-cache-candidate-contract.json').read_bytes())['original_files']
database=next(r for r in original_files if Path(r['archive_member']).name=='sequence-0.sqlite')
assert database['sha256']==changes['b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118']
out=Path('/home/lbin/rbf0050-canonical-source-join-db-binding-fix-preparation-20261102');out.mkdir(exist_ok=True)
dest=out/'join0050_canonical_source_receipt.py';body=updated.encode()
if dest.exists():assert dest.read_bytes()==body
else:dest.write_bytes(body)
proof=dict(source_original_SHA256=sha(raw),prepared_join_SHA256=sha(body),bytes=len(body),
 source_protocol_unmodified_except_sequence_binding=True,original_rank1_sequence_list_preserved=True,
 all_other_source_bytes_reversible=True,frozen_four_argument_metadata_root_signature_verified=True,
 actual0050_contract_SHA_verified=True,join_executed=False,numeric_or_model_executed=False,
 terminal_collection_and_current_registration_still_required=True,index_prior_required=18,
 full46_accepted=False,remote_path=str(dest))
print(json.dumps(dict(source=base64.b64encode(body).decode(),proof=proof)))
'''

def main():
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],
        input=json.dumps({'source':base64.b64encode(OLD.read_bytes()).decode()}),
        capture_output=True,text=True)
    assert run.returncode == 0, run.stderr
    result=json.loads(run.stdout)
    destination=HERE/'join0050_canonical_source_receipt_db_binding_fix.py'
    body=base64.b64decode(result['source'],validate=True)
    if destination.exists():assert destination.read_bytes()==body
    else:destination.write_bytes(body)
    with (HERE/'canonical-join-db-binding-fix-preparation-on112.json').open('x') as stream:
        json.dump(result['proof'],stream,indent=2);stream.write('\n')
    print(json.dumps(result['proof']))

if __name__=='__main__':main()
