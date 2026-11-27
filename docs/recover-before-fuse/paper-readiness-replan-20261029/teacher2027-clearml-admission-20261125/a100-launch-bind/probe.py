import hashlib,json,os
from pathlib import Path
from clearml import Task
name="teacher2027 A100 startup bind and external log readback once"
t=Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name=name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
t.reload()
assert t.data.last_worker=="10.100.34.18-A100:gpu4,5,6,7"
mount=Path('/teacher2027-original')
entry=next(row for row in Path('/proc/self/mountinfo').read_text().splitlines() if row.split()[4]==str(mount))
assert 'ro' in entry.split()[5].split(',') and ' - xfs ' in entry
original='rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c'
a=(mount/'rank-2/0010/sequence-0.sqlite').stat()
b=(Path('/clearml_agent_cache')/original/'rank-2/0010/sequence-0.sqlite').stat()
payload=json.dumps(dict(task=t.id,readonly_mount=True,original_inode_also_visible_via_default_cache=os.path.samestat(a,b),source_bytes=a.st_size,network_isolation_tested=False,numeric=False),sort_keys=True)
print('BIND_RESULT '+hashlib.sha256(payload.encode()).hexdigest()+' '+payload,flush=True)
t.close()
