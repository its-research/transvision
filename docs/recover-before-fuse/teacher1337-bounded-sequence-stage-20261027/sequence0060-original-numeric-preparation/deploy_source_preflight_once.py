"""Stage small immutable inputs and run source-only preflight, no numerical launch."""
from pathlib import Path
import hashlib,json,subprocess,shlex,datetime
P=Path(__file__).resolve().parent
W=P.parents[3]
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
ROOT='/home/lbin/rbf-teacher1337-sequence0060-original-prepared-20261028T0025'
REMOTE=r"""
import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root'])
assert not root.exists() and not root.is_symlink()
inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')
sources=Path('/home/lbin/rbf-teacher-oracle-container-probe-20261015/source-freezes')
sample=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0060')
assert all(x.is_dir() and not x.is_symlink() for x in (inputs,sources,sample))
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3
assert shutil.disk_usage(root.parent).free>2073169920+8*1024**3
assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',p['image']],text=True).strip()==p['image']
assert sum(len(r['text'].encode()) for r in p['files'].values())<2*1024**2
root.mkdir();(root/'output').mkdir();(root/'runtime').mkdir();namespace=root/'namespace';namespace.mkdir()
shutil.copytree(sources,namespace/'source-freezes',copy_function=os.link)
(namespace/'artifacts').mkdir();(namespace/'receipts').mkdir()
for name,pin in p['files'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 data=pin['text'].encode();assert hashlib.sha256(data).hexdigest()==pin['sha256']
 f=root/rel;f.parent.mkdir(exist_ok=True,parents=True)
 with f.open('xb') as stream:stream.write(data)
R='/Volumes/Data/test/recover-before-fuse'
cmd=['docker','run','--rm','--pull=never','--name','rbf-teacher1337-seq0060-input-preflight-20261028',
 '--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--workdir=/output']
for src,dst,ro in [(namespace,R,True),(inputs/'artifacts',R+'/artifacts',True),(inputs/'receipts',R+'/receipts',True),(inputs,'/inputs',True),(sample,'/sample',True),(root,'/job',True),(root/'runtime','/runtime',True),(root/'output','/output',False)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',p['image'],'-B','/job/preflight_sequence0060_original_inputs.py',p['contract_sha256']]
assert not any(x.startswith(('--cpus','--cpuset','--memory','--pids-limit')) for x in cmd)
result=subprocess.run(cmd,capture_output=True,text=True)
r={'root':str(root),'image':p['image'],'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'new_resource_caps_added':False,'numeric_started':False,'source_deleted':False}
(root/'sources-only-preflight-terminal.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r));sys.exit(result.returncode)
"""
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 claim=P/'remote-source-preflight-once.json'
 with claim.open('x') as stream:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'remote_root':ROOT,'numeric_started':False},stream)
 contractfile=P/'sequence0060-original-numeric-contract.json';contract=json.loads(contractfile.read_bytes())
 files={f.name:f for f in P.iterdir() if f.is_file() and f.suffix in ('.json','.py') and f.name!='deploy_source_preflight_once.py' and not f.name.startswith('remote-')}
 for name in contract['reader_sources']:files['runtime/'+name]=W/'tools/event_track_v2x'/name
 payload={'root':ROOT,'image':IMAGE,'contract_sha256':sha(contractfile.read_bytes()),'files':{name:{'text':file.read_text(),'sha256':sha(file.read_bytes())} for name,file in files.items()}}
 result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
 receipt={'at':datetime.datetime.now().astimezone().isoformat(),'SSH_returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'contract_sha256':payload['contract_sha256'],'published_file_bytes':sum(len(r['text'].encode()) for r in payload['files'].values()),'numeric_started':False}
 (P/'remote-source-preflight-observed.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt));raise SystemExit(result.returncode)
if __name__=='__main__':main()
