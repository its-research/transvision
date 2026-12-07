"""Verify complete transferred data package and deploy without overwriting."""
import json,subprocess,shlex
from pathlib import Path
R=Path(__file__).resolve().parent
REMOTE=r'''
import json,sys,tarfile,hashlib,os,resource,datetime
from pathlib import Path
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
p=json.load(sys.stdin);archive=Path('/home/lbin/rbf-independent-native-20261011/rbf-nominal-sidecars-seed3407-20261011.tar')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(archive.read_bytes())==p['sha256']
dest=Path(p['remote_destination']);assert not dest.exists(),'preserve existing destination'
with tarfile.open(archive) as t:
    members=t.getmembers();assert len(members)==len(p['members'])
    assert len({m.name for m in members})==len(members)
    for m in members:
        assert m.isfile() and '/' not in m.name and m.name in p['members']
        b=t.extractfile(m).read();r=p['members'][m.name]
        assert len(b)==r['bytes'] and sha(b)==r['sha256']
    dest.mkdir()
    for m in members:
        with (dest/m.name).open('xb') as f:f.write(t.extractfile(m).read())
for name,r in p['members'].items():
    b=(dest/name).read_bytes();assert len(b)==r['bytes'] and sha(b)==r['sha256']
receipt={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'archive_sha256':p['sha256'],'destination':str(dest),'all_members_readback_verified':True,'member_count':len(p['members']),'replay_executed':False,'scientific_acceptance':False}
(dest/'deployment-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''
p=json.loads((R/'nominal-sidecars-package.json').read_text())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),text=True,capture_output=True,timeout=90)
if r.returncode:raise RuntimeError(r.stderr)
receipt=json.loads(r.stdout);(R/'SSH112-nominal-sidecars-deployment.json').write_text(json.dumps(receipt,indent=2)+'\n');print(r.stdout)
