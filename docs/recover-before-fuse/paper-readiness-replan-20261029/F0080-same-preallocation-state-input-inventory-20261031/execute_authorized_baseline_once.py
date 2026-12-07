from pathlib import Path
import datetime,hashlib,json,subprocess,time,os
p=Path(__file__).resolve().parent
a=p/'direct-human-full66-baseline-once-approval.json'
sha=hashlib.sha256(a.read_bytes()).hexdigest()
py='/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
with (p/'authorized-baseline-wrapper-start.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),authorization_SHA=sha,automatic_retry=False),f,indent=2)
t=time.monotonic()
with (p/'authorized-baseline.stdout.log').open('xb') as out,(p/'authorized-baseline.stderr.log').open('xb') as err:
 r=subprocess.run([py,'-B',str(p/'run_full66_baseline_once.py'),'--authorization',str(a),'--authorization-sha256',sha],stdout=out,stderr=err)
v=dict(at=datetime.datetime.now().astimezone().isoformat(),returncode=r.returncode,wall_seconds=time.monotonic()-t,automatic_retry=False)
with (p/'authorized-baseline-wrapper-exit.json').open('x') as f:json.dump(v,f,indent=2)
print(json.dumps(v),flush=True)
raise SystemExit(r.returncode)
