"""Claim and exec exactly one approved local source extraction; no retry."""
from pathlib import Path
import datetime,hashlib,json,os,sys
P=Path(__file__).resolve().parent
entry=P/'materialize_once.py';controls=P/'software-controls-v2.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(entry)=='dbf24421812dfa680633fcdbd568b08dc47793dafabed4070d04d0517cea6934' and sha(controls)=='64b76f437865fd6d9d096e3ef744922c47cc262c951b85771b373bb4b1c1947e'
c=json.loads(controls.read_bytes());assert c['passed']==12 and c['candidate_SHA']==sha(entry) and c['network_or_numeric_calls']==0
assert not (P/'attempt-once').exists()
with (P/'launch-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry_SHA=sha(entry),controls_SHA=sha(controls),source_scope='existing local rank6 archive;write only seven0010 source files;verify entire stream35 members',automatic_retry=False,new_network_payload=False,numeric_execution=False),f,indent=2);f.write('\n')
os.execv(sys.executable,[sys.executable,'-B','-u',str(entry)])
