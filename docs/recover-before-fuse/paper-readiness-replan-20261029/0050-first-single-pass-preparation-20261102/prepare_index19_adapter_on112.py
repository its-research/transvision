"""Prepare a pinned metadata-only adapter; do not read/write any index."""
from pathlib import Path
import base64,json,shlex,subprocess
HERE=Path(__file__).absolute().parent
REMOTE=r'''
import ast,base64,hashlib,json,sys
from pathlib import Path
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460'
old=raw.decode();new=old.replace('0035','0050')
changes={
 "PRIOR = P / '0025-index-join-on112-20261102/original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json'":"PRIOR = P / '0035-index-join-on112-20261102/original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json'",
 '39162df8ecc3300f230cef679db29f9f73399f264f30b0815fbcbc8c2456e580':'bef136552f6440069c8fe238778d9a75ec2a1e19b1221eef8d71fa6dbe4d0f42',
 'join0050_canonical_source_receipt_remote.py':'join0050_canonical_source_receipt_db_binding_fix.py',
 'a44efdd82407c4ec3265e548f52142b2979f2aa5cd29376b4401d3eb810eaee1':'bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd',
 '68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d':'9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4',
 '2026-11-01T20:49:04.37120412Z':'2026-11-02T02:05:14.816563216Z',
 "receipt['events'] == proof['events'] == 117":"receipt['events'] == proof['events'] == 169",
 '== 2119':'== 3895','events=117':'events=169','observations=2119':'observations=3895','factor_rows=2119':'factor_rows=3895',
 'b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118':'d0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae',
 "prior['full_scoped_qualified_sequences'] == 17":"prior['full_scoped_qualified_sequences'] == 18",
 "prior['full_scoped_qualified_events'] == 2228 and prior['factor_qualified_rows'] == 54627":"prior['full_scoped_qualified_events'] == 2345 and prior['factor_qualified_rows'] == 56746",
 "output = OUT / 'original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json'":"output = OUT / 'original1337-nineteen-targets-nineteen-factors-current-source-join-20261102.json'",
 "result['full_scoped_qualified_sequences'] == 18 and result['full_scoped_qualified_events'] == 2345":"result['full_scoped_qualified_sequences'] == 19 and result['full_scoped_qualified_events'] == 2514",
 "result['factor_qualified_rows'] == 56746":"result['factor_qualified_rows'] == 60641"}
for before,after in changes.items():
 assert before in new,before
 new=new.replace(before,after)
compile(new,'checked_prior_and_canonical0050_index_adapter.py','exec')
ot,nt=ast.parse(old),ast.parse(new)
for name in ['sha','load_original','adapted_join']:
 a=next(n for n in ot.body if isinstance(n,ast.FunctionDef) and n.name==name)
 b=next(n for n in nt.body if isinstance(n,ast.FunctionDef) and n.name==name)
 assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),name
assert "prior['full_scoped_qualified_sequences'] == 18" in new
assert "original.checked_prior(PRIOR, PRIOR_SHA)" in new
assert "prior['full_scoped_qualified_labels'] + proof['labels']" in new
root=Path('/home/lbin/rbf0050-index19-source-preparation-20261102');root.mkdir(exist_ok=True)
dest=root/'checked_prior_and_canonical0050_index_adapter.py';body=new.encode()
if dest.exists():assert dest.read_bytes()==body
else:dest.write_bytes(body)
proof=dict(bytes=len(body),SHA256=hashlib.sha256(body).hexdigest(),original_adapter_SHA256=hashlib.sha256(raw).hexdigest(),
 original_loader_and_index_dispatch_AST_unchanged=True,prior18_required=True,
 target19_events2514_factors60641_only_after_completed_source_join=True,
 index_written=False,prior_read=False,numeric_or_model_executed=False,remote_path=str(dest))
print(json.dumps(dict(source=base64.b64encode(body).decode(),proof=proof)))
'''
def main():
    source=HERE.parent/'checked_prior_and_canonical0035_index_adapter.py'
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(dict(source=base64.b64encode(source.read_bytes()).decode())),capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    (HERE.parent/'checked_prior_and_canonical0050_index_adapter.py').write_bytes(base64.b64decode(result['source'],validate=True))
    with (HERE/'index19-adapter-preparation-on112.json').open('x') as f:json.dump(result['proof'],f,indent=2)
    print(json.dumps(result['proof']))
if __name__=='__main__':main()
