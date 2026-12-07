"""Check the source receipt version's reverse AST; no actual source receipts exist."""
from pathlib import Path
import subprocess,shlex,json,base64
D=Path(__file__).absolute().parent;P=D.parent
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-0010-source7-composite-condition-candidate-20261101')
pins={}
for name,encoded in p.items():
 raw=base64.b64decode(encoded,validate=True);compile(raw,name,'exec');q=root/name
 if q.exists():assert q.read_bytes()==raw
 else:q.write_bytes(raw)
 pins[name]=hashlib.sha256(raw).hexdigest()
sys.path.insert(0,str(root));import composite_source_receipt_reader as reader
reader.source_function()
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),sources=pins,original_source_reader_reverse_AST_equals_frozen_original=True,source_byte_SHA_EOF_identity_and_all7_receipt_predicates_preserved=True,old_exit0_not_fabricated=True,new_reader_requires_separate_original_failed_and_completed_repair=True,actual_original7_receipt_validation_executed=False,original7_payload_read_or_transferred=False,numeric_or_model_executed=False,actual_full0010_final_join_not_executed=True,full_scoped_qualification_not_claimed=True,Mac_computation=False)))
'''
payload={'composite_source_receipt_reader.py':base64.b64encode((D/'composite_source_receipt_reader.py').read_bytes()).decode(),'original-source7-reader.py':base64.b64encode((P/'check0010_parser_source7_stream_receipts_remote.py').read_bytes()).decode()}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
with (D/'source-reader-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
with (D/'source-reader-reverse-AST-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
