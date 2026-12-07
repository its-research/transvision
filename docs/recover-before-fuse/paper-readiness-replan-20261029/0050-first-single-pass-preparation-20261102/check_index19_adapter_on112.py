"""Run adapted original index guard controls on112, not a real index join."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import base64,hashlib,json,subprocess,sys
p=json.load(sys.stdin)
old=base64.b64decode(p['test'],validate=True).decode()
text=old.replace('0035','0050')
changes={
 'join0050_canonical_source_receipt_remote.py':'join0050_canonical_source_receipt_db_binding_fix.py',
 'a44efdd82407c4ec3265e548f52142b2979f2aa5cd29376b4401d3eb810eaee1':'bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd',
 '6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460':'4f82bed6772a22ae9c8030525e574caf902e5787e6762de33a3f254158db87ee',
 '2119':'3895','117':'169',
 'b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118':'d0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae',
 '68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d':'9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4',
 '2026-11-01T20:49:04.37120412Z':'2026-11-02T02:05:14.816563216Z',
 '/home/lbin/rbf0025-checked-prior-evidence-stage-20261102/index-output/original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json':'/home/lbin/rbf0035-index18-execution-20261102/output/original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json',
 '39162df8ecc3300f230cef679db29f9f73399f264f30b0815fbcbc8c2456e580':'bef136552f6440069c8fe238778d9a75ec2a1e19b1221eef8d71fa6dbe4d0f42',
 "joined['full_scoped_qualified_sequences']==18":"joined['full_scoped_qualified_sequences']==19",
 "joined['full_scoped_qualified_events']==2345":"joined['full_scoped_qualified_events']==2514",
 "joined['factor_qualified_rows']==56746":"joined['factor_qualified_rows']==60641",
 'old17 rows':'old18 rows','actual_prior17_SHA_verified':'actual_prior18_SHA_verified',
 "root/'original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json'":"root/'original1337-nineteen-targets-nineteen-factors-current-source-join-20261102.json'"}
for before,after in changes.items():
 assert before in text,before
 text=text.replace(before,after)
root=Path('/home/lbin/rbf0050-index19-source-preparation-20261102')
assert hashlib.sha256((root/'checked_prior_and_canonical0050_index_adapter.py').read_bytes()).hexdigest()=='4f82bed6772a22ae9c8030525e574caf902e5787e6762de33a3f254158db87ee'
compile(text,'index19_guard_controls.py','exec')
path=root/'index19_guard_controls.py'
with path.open('x') as f:f.write(text)
r=subprocess.run([sys.executable,'-B',str(path)],input=json.dumps(dict(writer=p['writer'],original_join=p['original_join'])),text=True,capture_output=True)
with (root/'guard-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);assert v['count']==24 and v['qualified_index_not_written'] is True
v['derived_test_SHA256']=hashlib.sha256(text.encode()).hexdigest()
v['original_test_SHA256']=hashlib.sha256(old.encode()).hexdigest()
print(json.dumps(v))
'''
def main():
    files=dict(test=H.parent/'0035-first-single-pass-preparation-20261102/check_index18_adapter_on112.py',writer=H/'join0050_canonical_source_receipt_db_binding_fix.py',original_join=H.parent/'join_collected_teacher1337_receipt.py')
    payload={k:base64.b64encode(q.read_bytes()).decode() for k,q in files.items()}
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (H/'index19-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'index19-software-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
