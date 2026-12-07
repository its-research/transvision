"""Claim and exec exactly one approved local source extraction; no retry."""
from pathlib import Path
import datetime,hashlib,json,os,sys
P=Path(__file__).resolve().parent
entry=P/'materialize_once.py';controls=P/'software-controls.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(entry)=='90185a435e436f40c50a542414dd1d0d4c8992a65641c26835138da5dca3238c' and sha(controls)=='aceecb31879b82811ab40f31fc586aa3cc1b05fe2bc56c64c7926a7cd5842cf3'
c=json.loads(controls.read_bytes());assert c['passed']==10 and c['candidate_SHA']==sha(entry) and c['network_or_numeric_calls']==0
assert not (P/'attempt-once').exists()
with (P/'launch-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry_SHA=sha(entry),controls_SHA=sha(controls),source_scope='existing local rank0 archive to new local original files only',automatic_retry=False,new_network_payload=False,numeric_execution=False),f,indent=2);f.write('\n')
os.execv(sys.executable,[sys.executable,'-B','-u',str(entry)])
