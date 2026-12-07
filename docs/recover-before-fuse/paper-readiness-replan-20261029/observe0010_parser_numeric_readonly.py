"""One bounded observation of the original0010 attempt. Mac transports only."""
from pathlib import Path
import argparse
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
ATTEMPT = HERE / '0010-no-Mac-current-once-readiness-20261101'

REMOTE = r'''
from pathlib import Path
import subprocess,json,sys,datetime,time,os
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
assert json.loads((root/'numeric-launch.json').read_bytes())==p['launch']
x=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert x['Id']==p['cid'] and x['State']['StartedAt']==p['started']
assert x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert x['Name']=='/rbf-original1337-retry0010-jumps-once-20261029-numeric'
assert x.get('RestartCount',0)==0
def sample(pid):
 if not pid:return None
 try:
  fields=(Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()
  return {'cpu_ticks':int(fields[11])+int(fields[12]),'process_start_ticks':int(fields[19])}
 except FileNotFoundError:return None
now=datetime.datetime.now(datetime.timezone.utc)
started=datetime.datetime.fromisoformat(p['started'][:26]+'+00:00')
pid=x['State']['Pid'];before=sample(pid);t0=time.monotonic()
if before:time.sleep(5)
after=sample(pid);dt=time.monotonic()-t0
final=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert final['Id']==p['cid'] and final['State']['StartedAt']==p['started']
assert final.get('RestartCount',0)==0
same=(before is not None and after is not None and before['process_start_ticks']==after['process_start_ticks'] and final['State']['Pid']==pid)
hz=os.sysconf('SC_CLK_TCK')
logs=subprocess.run(['docker','logs','--tail','6',p['cid']],capture_output=True,text=True,check=True)
terminal=root/'output/verification/terminal.json'
if terminal.is_file():assert not terminal.is_symlink() and terminal.stat().st_size<=2*1024**2
print(json.dumps(dict(at=now.astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),container=p['cid'],state=final['State'],wall_seconds_since_original_start=(now-started).total_seconds(),current_attempt_only=True,CPU_sample_wall_seconds=dt,CPU_sample_same_process_proven=same,CPU_seconds_delta=(after['cpu_ticks']-before['cpu_ticks'])/hz if same else None,process_CPU_seconds=after['cpu_ticks']/hz if same else None,last_logs=logs.stdout.splitlines(),stderr=logs.stderr,terminal=json.loads(terminal.read_bytes()) if terminal.is_file() else None,CPU_growth_alone_not_scientific_acceptance=True,signals_sent=False,Mac_numeric_or_SHA_work=False)))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    output = args.output.absolute()
    assert output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not output.exists() and not any(p.is_symlink() for p in (output, *output.parents))
    receipt = json.loads((ATTEMPT / 'numeric-launch-result.json').read_bytes())
    assert receipt['actual_SSH_exit_code'] == 0 and receipt['mode'] == 'numeric'
    launch = json.loads(receipt['stdout'])
    original = json.loads((ATTEMPT / 'original-numeric-start-observation.json').read_bytes())
    assert launch['actual_docker_launch_exit_code'] == 0
    assert launch['container_ID'] == original['Id']
    payload = dict(launch=launch, cid=original['Id'], started=original['State']['StartedAt'])
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
         'lbin@10.100.35.112', 'python3 -c ' + shlex.quote(REMOTE)],
        input=json.dumps(payload), capture_output=True, text=True, timeout=90)
    with output.open('x') as stream:
        json.dump(dict(SSH_exit=result.returncode, stdout=result.stdout, stderr=result.stderr), stream, indent=2)
    assert result.returncode == 0, result.stderr
    print(result.stdout)


if __name__ == '__main__':
    main()
