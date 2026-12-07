"""One SSH read-only inspection of the already-consumed rank7 attempt."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess

P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
query=P/'readonly_remote_query.py'
started=datetime.datetime.now().astimezone().isoformat()
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3','-'],
                 input=query.read_text(),capture_output=True,text=True,timeout=65)
record=dict(local_started_at=started,local_finished_at=datetime.datetime.now().astimezone().isoformat(),
            query_sha256=sha(query),ssh_returncode=p.returncode,ssh_stderr=p.stderr,
            read_only=True,source_attempts_started=0,process_signals_sent=0,resource_limits_changed=False)
if p.returncode==0:record['remote']=json.loads(p.stdout)
else:record['failed_stdout']=p.stdout
with (P/'rank7-remote-failure-evidence.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record,indent=2))
