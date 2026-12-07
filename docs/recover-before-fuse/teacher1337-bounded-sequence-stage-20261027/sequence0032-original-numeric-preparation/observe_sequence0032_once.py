"""Read actual container/proc/progress once; never mutate or infer terminal on timeout."""
from pathlib import Path
import argparse,datetime,json,subprocess,shlex,hashlib
P=Path(__file__).resolve().parent
REMOTE=r"""
from pathlib import Path
import os,json,time,subprocess,hashlib
root=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253');name='rbf-teacher1337-seq0032-original-numeric-20261027'
r=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
assert r.returncode==0,r.stderr
a=json.loads(r.stdout)[0];state=a['State'];pid=state['Pid'];threads=[]
if state['Running']:
 for f in sorted(Path('/proc').joinpath(str(pid),'task').glob('*/stat')):
  try:
   raw=f.read_text();q=raw[raw.rfind(')')+2:].split();threads.append({'TID':int(f.parent.name),'state':q[0],'CPU_seconds':(int(q[11])+int(q[12]))/os.sysconf('SC_CLK_TCK')})
  except (OSError,ProcessLookupError):pass
log=root/'numeric-progress.log';lines=log.read_text().splitlines() if log.exists() else []
progress=[]
for line in lines[-15:]:
 try:progress.append(json.loads(line))
 except json.JSONDecodeError:progress.append({'text':line[:400]})
terminal=root/'numeric-supervisor-terminal.json'
print(json.dumps({'at':time.time(),'container_name':name,'state':state,'threads':threads,'thread_CPU_total_seconds':sum(x['CPU_seconds'] for x in threads),'last_progress':progress,'log_bytes':log.stat().st_size if log.exists() else 0,'log_mtime':log.stat().st_mtime if log.exists() else None,'resource_hostconfig':{k:a['HostConfig'].get(k) for k in ('NanoCpus','CpuQuota','CpusetCpus','Memory','MemorySwap','PidsLimit')},'supervisor_terminal':json.loads(terminal.read_text()) if terminal.exists() else None,'numeric_accepted':False,'task_mutated':False}))
"""
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert a.output.is_absolute() and not a.output.exists()
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 if r.returncode:raise RuntimeError('Read-only observation failed; do not treat existing process as terminal: '+r.stderr[:500])
 v=json.loads(r.stdout);v['SSH_observed_exit_code']=r.returncode;v['monitor_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 a.output.write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
if __name__=='__main__':main()
