"""Independently read already collected original files; no network, workers/model.

The future ClearML collector must first verify registered archive SHA and task
identity. This directory reader alone cannot prove publication/platform identity.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,sys
from validate_gc_worker_evidence import strict_json,validate_gc_evidence

def main():
    if sys.flags.optimize:raise RuntimeError('enabled independent assertions required')
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--pins',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.directory.absolute();assert root.is_dir() and not root.is_symlink()
    files={};entries=[]
    for f in sorted(root.rglob('*')):
        assert not f.is_symlink()
        if f.is_dir():continue
        assert f.is_file();raw=f.read_bytes();name=f.relative_to(root).as_posix()
        files[name]=raw;entries.append(dict(name=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    report=strict_json(files['gc-worker-pipeline-result.json']);pins=strict_json(a.pins.read_bytes())
    result=validate_gc_evidence(report,files,pins)
    out=dict(at=datetime.datetime.now().astimezone().isoformat(),directory=str(root),independent_reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pins_sha256=hashlib.sha256(a.pins.read_bytes()).hexdigest(),files=entries,result=result,platform_task_and_registered_archive_identity_verified_by_this_reader=False)
    with a.output.open('x') as stream:json.dump(out,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
if __name__=='__main__':main()
