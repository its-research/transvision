PRODUCER='286ef5b5691a4d62b845ae459b057375'
EXPECTED='f1e37f38b8da59eadf23bca3a52a7cdee95438710080fa4ac9a6db4a6eb907e8'
import hashlib,json,os
from pathlib import Path
from clearml import Task
t=Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name="teacher2027 A100 separate container witness readback once",reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
t.reload()
assert t.data.last_worker=="10.100.34.18-A100:gpu4,5,6,7"
producer=Task.get_task(task_id=PRODUCER)
assert str(producer.status)=="completed" and producer.id!=t.id
path=Path("/rbf-readback-witness/witness.bin")
mount=next(r for r in Path("/proc/self/mountinfo").read_text().splitlines() if r.split()[4]==str(path.parent))
assert "ro" in mount.split()[5].split(",")
with path.open("rb") as f:
    raw=f.read(1025)
    assert len(raw)==1024 and f.read(1)==b""
sha=hashlib.sha256(raw).hexdigest()
assert sha==EXPECTED
assert t.upload_artifact("externally-read-witness",artifact_object=path,wait_on_upload=True,retries=0)
payload=json.dumps(dict(task=t.id,producer=producer.id,witness_bytes=len(raw),witness_sha256=sha,producer_status=str(producer.status),numeric=False),sort_keys=True)
print("BIND_RESULT "+hashlib.sha256(payload.encode()).hexdigest()+" "+payload,flush=True)
t.close()
