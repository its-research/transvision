"""Synthetic admission inside an ordinary A100 ClearML worker."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from clearml import Task

NAME = "teacher2027 A100 controlled mount network and collector synthetic admission once"
task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name=NAME,
                 reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,
                 output_uri="http://10.100.34.118:8081")
task.reload()
assert task.data.last_worker == "10.100.34.18-A100:gpu4,5,6,7"
root = Path(tempfile.mkdtemp(dir="/clearml_agent_cache",prefix="teacher2027-synthetic-"))
source = root / "fixture"
source.write_bytes(os.urandom(512))
expected = hashlib.sha256(source.read_bytes()).hexdigest()
child = """
import errno,hashlib,json,os,sys,subprocess
from pathlib import Path
src,outer_net,expected=sys.argv[1:]
subprocess.run(['mount','--bind',src,src],check=True)
subprocess.run(['mount','-o','remount,bind,ro',src],check=True)
assert os.readlink('/proc/self/ns/net') != outer_net
assert set(os.listdir('/sys/class/net')) <= {'lo'} or not Path('/proc/net/route').read_text().splitlines()[1:]
assert not Path('/proc/net/route').read_text().splitlines()[1:]
try:
    fd=os.open(src,os.O_WRONLY)
except OSError as exc:
    assert exc.errno==errno.EROFS
else:
    os.close(fd)
    raise RuntimeError('synthetic input writable')
assert hashlib.sha256(Path(src).read_bytes()).hexdigest()==expected
print(json.dumps({'digest':expected,'isolated_net':os.readlink('/proc/self/ns/net')}))
"""
report = dict(task_id=task.id,worker=task.data.last_worker,fixture_sha256=expected,numerical_started=False,
              tools={k:shutil.which(k) for k in ('unshare','mount','bwrap')})
try:
    cmd=['unshare','--user','--map-root-user','--mount','--net','--fork',sys.executable,'-c',child,str(source),os.readlink('/proc/self/ns/net'),expected]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
    report.update(child_exit=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
    report['synthetic_pass']=proc.returncode==0 and json.loads(proc.stdout)['digest']==expected
except Exception as exc:
    report.update(synthetic_pass=False,error=str(exc))
result=root/'result.json'
result.write_text(json.dumps(report,indent=2))
assert task.upload_artifact('isolation-result',artifact_object=result,wait_on_upload=True,retries=0)
print(json.dumps(report),flush=True)
task.flush(wait_for_uploads=True)
task.close()
sys.exit(0 if report['synthetic_pass'] else 1)
