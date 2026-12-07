"""Package pinned full schedules and relocated admission data; no replay."""
import hashlib,io,json,tarfile
from pathlib import Path
R=Path(__file__).resolve().parent
remote='/home/lbin/rbf-independent-native-20261011/nominal-sidecars-seed3407-20261011'
files={}
def sha(b): return hashlib.sha256(b).hexdigest()
for split in ('train','official_test'):
    admission=json.loads((R/f'{split}-seed3407-nominal-admission.json').read_bytes())
    relocated={}
    for role,rec in admission.items():
        data=Path(rec['path']).read_bytes()
        assert sha(data)==rec['sha256'],(split,role)
        name=f'{split}-{role}.json'
        files[name]=data
        relocated[role]={'path':remote+'/'+name,'sha256':sha(data)}
    files[f'{split}-admission.json']=(json.dumps(relocated,indent=2)+'\n').encode()
for row in json.loads((R/'schedule-candidates.json').read_bytes())['outputs']:
    p=Path(row['path']); data=p.read_bytes()
    assert sha(data)==row['sha256']
    assert len(data.splitlines())==row['events']
    files[p.name]=data
archive=Path('/private/tmp/rbf-nominal-sidecars-seed3407-20261011.tar')
with tarfile.open(archive,'x') as t:
    for name,data in sorted(files.items()):
        info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
        t.addfile(info,io.BytesIO(data))
proof={'archive':str(archive),'sha256':sha(archive.read_bytes()),'bytes':archive.stat().st_size,'remote_destination':remote,'members':{k:{'sha256':sha(v),'bytes':len(v)} for k,v in sorted(files.items())},'remote_deployed':False,'replay_executed':False,'scientific_acceptance':False}
(R/'nominal-sidecars-package.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps({'members':len(files),'bytes':proof['bytes'],'sha256':proof['sha256']}))
