"""Claim and exec exactly one approved local source extraction; no retry."""
from pathlib import Path
import datetime,hashlib,json,os,sys
P=Path(__file__).resolve().parent
entry=P/'materialize_once.py';controls=P/'software-controls.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(entry)=='0b8e324859fab420f3484c3280231817200917502ff19c7d7807143dd9905c40' and sha(controls)=='edaff27ab0bf514c0bdf883cff68126826579c97c5f2e465a7df5447b1d0251d'
c=json.loads(controls.read_bytes());assert c['passed']==10 and c['candidate_SHA']==sha(entry) and c['network_or_numeric_calls']==0
assert not (P/'attempt-once').exists()
with (P/'launch-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry_SHA=sha(entry),controls_SHA=sha(controls),source_scope='existing local rank1 archive to new local original files only',automatic_retry=False,new_network_payload=False,numeric_execution=False),f,indent=2);f.write('\n')
os.execv(sys.executable,[sys.executable,'-B','-u',str(entry)])
