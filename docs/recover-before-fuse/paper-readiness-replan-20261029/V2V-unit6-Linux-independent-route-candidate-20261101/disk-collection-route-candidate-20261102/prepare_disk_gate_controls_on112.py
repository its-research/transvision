"""Transport source only; syntax, hashes, rejection and original formula controls on112."""
from pathlib import Path
import base64,json,subprocess,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,importlib.util,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');L=root/'namespace/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101';D=L/'disk-collection-route-candidate-20261102';D.mkdir(exist_ok=True)
b=base64.b64decode(p['source'],validate=True);compile(b,'disk_collection_capacity_gate.py','exec');target=D/'disk_collection_capacity_gate.py'
if target.exists():assert target.read_bytes()==b
else:target.write_bytes(b)
sys.path.insert(0,str(L));spec=importlib.util.spec_from_file_location('disk_candidate',target);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.source_bindings()
positive='41 20 8:1 /clearml_agent_cache /Volumes/Data/test/recover-before-fuse rw,relatime - ext4 /dev/sda1 rw\n'
assert m.containing_mount('/Volumes/Data/test/recover-before-fuse/collection',positive)['filesystem']=='ext4'
reject=[]
for fs in ['tmpfs','overlay','nfs','fuse.sshfs','unknown']:
 bad=positive.replace(' - ext4 ',' - '+fs+' ')
 try:m.containing_mount('/Volumes/Data/test/recover-before-fuse/collection',bad)
 except AssertionError:reject.append('filesystem/'+fs)
 else:raise AssertionError('Unsupported backing accepted')
for name,bad in [('readonly',positive.replace('rw,relatime','ro,relatime')),('missing',positive.replace('/Volumes/Data/test/recover-before-fuse','/elsewhere'))]:
 try:m.containing_mount('/Volumes/Data/test/recover-before-fuse/collection',bad)
 except AssertionError:reject.append(name)
 else:raise AssertionError('Invalid mount accepted')
root='/Volumes/Data/test/recover-before-fuse/collection'
# The real old function is used directly. No frozen source or formula copied/replaced.
plan={'all_materialized_member_bytes':4096};arts={'archive':{'bytes':1024},'seal':{'bytes':512}}
required=1024+512+4096+26690158+512*1024**2
s=m.storage
assert not s.capacity(plan,arts,storage_kind='disk',available_bytes=required+8*1024**3,MemAvailable_bytes=9*1024**3)['admitted']
assert s.capacity(plan,arts,storage_kind='disk',available_bytes=required+8*1024**3+1,MemAvailable_bytes=9*1024**3)['admitted']
assert not s.capacity(plan,arts,storage_kind='disk',available_bytes=required+8*1024**3+1,MemAvailable_bytes=8*1024**3)['admitted']
assert not s.capacity({'all_materialized_member_bytes':4097},arts,storage_kind='disk',available_bytes=required+8*1024**3+1,MemAvailable_bytes=9*1024**3)['admitted']
result=dict(at=datetime.datetime.now().astimezone().isoformat(),source_bytes=len(b),source_SHA256=hashlib.sha256(b).hexdigest(),original_three_source_pins_passed=True,positive_native_mount_parser_passed=True,rejected_mount_cases=reject,original_disk_formula_boundary_cases_passed=4,actual_worker_mount_qualified=False,full_registered_archive_proof_still_required=True,actual_gate_against_live_unit6_not_run=True,original_numerical_sources_changed=False,model_or_event_recomputation=False,full_route_qualified=False,Mac_computation=False)
with (D/'software-controls-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],input=json.dumps({'source':base64.b64encode((D/'disk_collection_capacity_gate.py').read_bytes()).decode()}),capture_output=True,text=True,timeout=90)
with (D/'software-execution.json').open('x') as f:json.dump({'exit':r.returncode,'stderr':r.stderr,'Mac_computation':False},f)
assert r.returncode==0,r.stderr
with (D/'software-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
