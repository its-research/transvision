from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
OLD=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026/paired-runtime-job.tar.gz')
CODE=r'''
from pathlib import Path,PurePosixPath
import sys,json,base64,hashlib,io,tarfile,gzip
p=json.load(sys.stdin);raw=base64.b64decode(p['archive'],validate=True);assert len(raw)==1791255 and hashlib.sha256(raw).hexdigest()=='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'
root=Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102');root.mkdir(exist_ok=False);job=root/'job';job.mkdir();before={}
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
 for member in archive:
  rel=PurePosixPath(member.name);assert member.isfile() and not rel.is_absolute() and '..' not in rel.parts and member.name not in before
  b=archive.extractfile(member).read();assert len(b)==member.size;q=job/str(rel);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b);before[member.name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
alias=job/'cuda-fresh/frozen_cpu_reference.py';assert not alias.exists();oracle=(job/'cuda-fresh/oracle.py').read_bytes();assert hashlib.sha256(oracle).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58';alias.write_bytes(oracle)
pins_path=job/'source-pins.json';pins=json.loads(pins_path.read_bytes());assert 'cuda-fresh/frozen_cpu_reference.py' not in pins;pins['cuda-fresh/frozen_cpu_reference.py']=hashlib.sha256(oracle).hexdigest();pins_path.write_text(json.dumps(pins,sort_keys=True,indent=2)+'\n')
after={str(q.relative_to(job)):dict(bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest()) for q in job.rglob('*') if q.is_file()}
assert set(after)-set(before)=={'cuda-fresh/frozen_cpu_reference.py'} and set(before)-set(after)==set()
changed=[n for n in before if before[n]!=after[n]];assert changed==['source-pins.json'],changed
for n,digest in pins.items():assert after[n]['sha256']==digest
package=root/'paired-runtime-job-reference-alias-repair.tar.gz'
with package.open('xb') as f:
 with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
  with tarfile.open(fileobj=z,mode='w',format=tarfile.PAX_FORMAT) as archive:
   for name,info in sorted(after.items()):
    member=tarfile.TarInfo(name);member.size=info['bytes'];member.mode=0o444;member.mtime=0;archive.addfile(member,io.BytesIO((job/name).read_bytes()))
with tarfile.open(package,'r:gz') as archive:
 actual={}
 for member in archive:
  b=archive.extractfile(member).read();actual[member.name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 assert actual==after
b=package.read_bytes();report=dict(original_package_bytes=len(raw),original_package_SHA256=hashlib.sha256(raw).hexdigest(),new_package_bytes=len(b),new_package_SHA256=hashlib.sha256(b).hexdigest(),member_count=len(after),unpacked_bytes=sum(v['bytes'] for v in after.values()),only_added_member='cuda-fresh/frozen_cpu_reference.py',added_member_bytes=9628,added_member_SHA256=hashlib.sha256(oracle).hexdigest(),only_changed_existing_member='source-pins.json',all_previous_code_and_gate_and_reuse_members_unchanged=True,source_pin_map_and_independent_tar_readback_passed=True,original_model_input_budget_and_tolerance_not_changed=True,published=False,scientific_retry_executed=False)
(root/'package-readback.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,package=base64.b64encode(b).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(archive=base64.b64encode(OLD.read_bytes()).decode())),capture_output=True,text=True,timeout=60);(H/'alias-package-build-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;v=json.loads(r.stdout);(H/'paired-runtime-job-reference-alias-repair.tar.gz').write_bytes(base64.b64decode(v['package'],validate=True));(H/'alias-package-readback-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
