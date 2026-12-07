"""Synthetic full stream/container checks; no original input export."""
import base64,hashlib,json,shlex,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
HELPERS=HERE.parent/'teacher-compact-storage-20261014'
sys.path.insert(0,str(HELPERS))
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle
from launch_phase_window_sqlite_profile_ssh112 import HARNESS

def main():
 receipt=HERE/'input-receiver-linux-launch-20261019.json'
 assert not receipt.exists()
 harness=HARNESS.replace('from guard_first_container_supervisor_candidate import supervise','from guard_first_input_supervisor_candidate import supervise')
 harness=harness.replace(" '--mount','type=bind,src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly',\n",'')
 harness=harness.replace("result=supervise(","source=(r/'payload.bin').open('rb')\nresult=supervise(")
 harness=harness.replace("request={'source_pins':pins}","request={'manifest_sha256':hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest(),'payload_bytes':3}")
 harness=harness.replace("expected_guard_sha256=pins['exact_container_wall_guard.py'])","expected_guard_sha256=pins['exact_container_wall_guard.py'],payload_source_fd=source.fileno(),payload_bytes=3)\nsource.close()")
 files={}
 for case,payload in [('valid',b'abc'),('bad-sha',b'abX')]:
  raw=json.dumps({'files':[{'bundle_relative_path':'data/value','bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}],'total_bytes':3}).encode()
  subset={'job.py':(HERE/'input_receiver_job_candidate.py').read_bytes(),'harness.py':harness.encode(),'manifest.json':raw,'payload.bin':payload}
  for name in ('guard_first_input_supervisor_candidate.py','guarded_input_stream_candidate.py','receive_input_bundle_candidate.py'):
   subset[name]=(HERE/name).read_bytes()
  subset['exact_container_wall_guard.py']=(HELPERS/'exact_container_wall_guard.py').read_bytes()
  subset['qualification-contract.json']=json.dumps({'resource_contract':{'CPU_affinity':[2],'RAM_bytes':2147483648,'swap_bytes':0,'wall_seconds':240},'manifest_sha256':hashlib.sha256(raw).hexdigest(),'max_input_bytes':134217728,'expected_bytes':3,'expected_files':1}).encode()
  subset['source-pins.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in subset.items()}).encode()
  files.update({case+'/'+n:b for n,b in subset.items()})
 outer="""from pathlib import Path
import subprocess,sys,json
r=Path(__file__).resolve().parent
for name in ('valid','bad-sha'):
 subprocess.run([sys.executable,str(r/name/'harness.py')],check=True)
print(json.dumps({'synthetic_controls_finished':True}))
"""
 files['harness.py']=outer.encode()
 deploy=lifecycle.DEPLOY.replace(" assert '/' not in name"," rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts").replace(" assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)"," assert hashlib.sha256(raw).hexdigest()==spec['sha256']\n f=r/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)")
 # Each child directory needs a globally unique container name.
 harness_name="'container_name':r.name"
 for case in ('valid','bad-sha'):
  s=files[case+'/harness.py'].decode().replace(harness_name,"'container_name':'rbf-input-controls-20261019-'+r.name").replace("'--name',r.name","'--name','rbf-input-controls-20261019-'+r.name")
  files[case+'/harness.py']=s.encode()
  pins=json.loads(files[case+'/source-pins.json']);pins['harness.py']=hashlib.sha256(s.encode()).hexdigest();files[case+'/source-pins.json']=json.dumps(pins).encode()
 for name,raw in files.items():
  if name.endswith('.py'):compile(raw,name,'exec')
 value={'root':'/home/lbin/rbf-input-controls-20261019','files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
 report={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':{n:hashlib.sha256(b).hexdigest() for n,b in files.items()},'real_input_exported':False,'scientific_acceptance':False}
 with receipt.open('x') as f:json.dump(report,f,indent=2)
 print(json.dumps(report));raise SystemExit(run.returncode)
if __name__=='__main__':main()
