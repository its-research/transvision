"""Read already registered rank archives without claiming terminal completion."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit

from collect_outputs import TASK_ID, validate_artifact


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024**2),b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--artifact",choices=[f"replay-rank{i}" for i in range(4)],required=True)
    args=parser.parse_args()
    output=args.output.absolute()
    assert output.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    assert not any(p.is_symlink() for p in (output,*output.parents))
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task=Task.get_task(task_id=TASK_ID)
    assert str(task.status) in ("in_progress","completed")
    here=Path(__file__).resolve().parent
    submission=json.loads((here/"full-submission.json").read_text())
    assert submission["task_id"]==TASK_ID
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==submission["plan"]["bootstrap_sha256"]
    registered={}
    for artifact in task.data.execution.artifacts:
        row=artifact.to_dict();name=validate_artifact(row,registered)
        if name == args.artifact:
            registered[name]={k:row[k] for k in ("uri","hash","content_size")}
    assert registered,"No registered rank archive yet"
    assert shutil.disk_usage(output.parent).free > sum(r["content_size"] for r in registered.values())+8*1024**3
    output.mkdir(exist_ok=False)
    record=dict(task_id=TASK_ID,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                submission_sha256=sha(here/"full-submission.json"),
                collector_sha256=sha(Path(__file__)),collector_name=Path(__file__).name,registered_artifacts=registered,downloads={},
                terminal_collection=False,scientific_acceptance=False)
    evidence=output/"prefetch.json"
    def save():evidence.write_text(json.dumps(record,indent=2)+"\n")
    save()
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        for name,row in registered.items():
            url=urlsplit(row["uri"])
            assert url.scheme=="http" and url.netloc in ("10.100.34.118:8081","10.100.35.118:8081")
            target=output/name;partial=output/(name+".partial")
            digest,total=hashlib.sha256(),0
            with http.get(row["uri"],stream=True,timeout=(15,120),allow_redirects=False) as response:
                response.raise_for_status();assert response.status_code==200
                with partial.open("xb") as stream:
                    for data in response.iter_content(1024**2):
                        total+=len(data);assert total<=row["content_size"]
                        digest.update(data);stream.write(data)
            assert total==row["content_size"] and digest.hexdigest()==row["hash"]
            partial.rename(target)
            record["downloads"][name]=dict(bytes=total,sha256=digest.hexdigest())
            save()
            print(json.dumps(dict(artifact=name,bytes=total,full_SHA_readback=True)),flush=True)
    task.reload()
    current={a.key:a.to_dict() for a in task.data.execution.artifacts}
    for key,row in registered.items():
        assert {k:current[key][k] for k in row}==row
    record["selected_rank_archives_full_byte_readback_complete"]=True
    record["finished_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    print(json.dumps(dict(output=str(output),archives=len(registered),terminal_collection=False)))


if __name__=="__main__":main()
