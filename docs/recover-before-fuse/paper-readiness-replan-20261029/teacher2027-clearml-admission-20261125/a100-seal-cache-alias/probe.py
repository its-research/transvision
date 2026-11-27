import hashlib,json,os
from pathlib import Path
from clearml import Task
name="teacher2027 A100 original and canonical alias read-only plus witness once"
t=Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name=name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
t.reload()
assert t.data.last_worker=="10.100.34.18-A100:gpu4,5,6,7"
mount=Path('/teacher2027-original')
entry=next(row for row in Path('/proc/self/mountinfo').read_text().splitlines() if row.split()[4]==str(mount))
assert 'ro' in entry.split()[5].split(',') and ' - xfs ' in entry
original='rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c'
a=(mount/'rank-2/0010/sequence-0.sqlite').stat()
b=(Path('/clearml_agent_cache')/original/'rank-2/0010/sequence-0.sqlite').stat()
alias = Path('/clearml_agent_cache') / original
lines=Path('/proc/self/mountinfo').read_text().splitlines()
alias_mount=next(row for row in lines if row.split()[4]==str(alias))
assert 'ro' in alias_mount.split()[5].split(',') and ' - xfs ' in alias_mount
assert os.path.samestat(a,b)
# Store a synthetic witness outside the immutable inputs for an independent reader.
out=Path('/clearml_agent_cache') / ('rbf-synthetic-witness-'+t.id)
out.mkdir(exist_ok=False)
data=os.urandom(1024)
with (out/'witness.bin').open('xb') as f:
    f.write(data)
    f.flush()
    os.fsync(f.fileno())
payload=json.dumps(dict(task=t.id,readonly_mount=True,canonical_cache_path_readonly=True,
    same_inode=True,witness_sha256=hashlib.sha256(data).hexdigest(),witness_bytes=len(data),
    network_isolation_tested=False,numeric=False),sort_keys=True)
print('BIND_RESULT '+hashlib.sha256(payload.encode()).hexdigest()+' '+payload,flush=True)
t.close()
