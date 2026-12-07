"""Export completed original collector outputs; Mac is transport/storage only.

112 supplies a fully hashed file inventory and an uncompressed transport stream.
Every saved file is subsequently streamed back to the frozen SHA-only verifier
on112. No Mac hashes, model/oracle calls, compression or archive copy are used.
"""
from pathlib import Path,PurePosixPath
import argparse,json,shlex,subprocess,sys,shutil
P=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
ROOT='/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl'
DEST=B/'terminal-collection-output/attempt-once'
HELPER_SHA='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
META=r'''
from pathlib import Path
import sys,json,hashlib,subprocess,datetime
root=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl');out=root/'terminal-output-parent/attempt-once'
end=root/'final-collector-exit.json'
if not end.exists():
 print(json.dumps(dict(ready=False,reason='original final collector has no terminal record',source_payload_read=False)));raise SystemExit(0)
e=json.loads(end.read_bytes())
if e['collector_exit_code']!=0:
 print(json.dumps(dict(ready=False,reason='original final collector failed; preserve and review without retry',source_payload_read=False)));raise SystemExit(0)
assert e['original_collector_unmodified'] is True and e['numeric_oracles_reexecuted'] is False
x=json.loads(subprocess.check_output(['docker','inspect',e['container']['Id']],text=True))[0]
assert x['Id']==e['container']['Id'] and x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert x['State']['Status']=='exited' and x['State']['ExitCode']==0 and not x['State']['OOMKilled'] and x['RestartCount']==0
receipt=json.loads((out/'terminal-remaining45-collection.json').read_bytes());join=json.loads((out/'full46-source-bound-join/complete46-source-bound-numeric-join.json').read_bytes())
assert receipt['task_id']=='18abed2123c14d63ac411ec7ea6ba611' and receipt['task_status_snapshot']=='completed' and receipt['all_downloaded_SHA_read_back'] is True
assert join['all46_complete_reports_numerically_joined'] and join['all_original_per_report_gates_preserved']
assert join['sequences']==46 and join['events']==7445 and join['factor_rows']==223355 and join['targets']==5560061
assert join['full_teacher_scientific_acceptance'] is False and join['priority_training_admitted'] is False
if sys.argv[1]=='check':
 print(json.dumps(dict(ready=True,actual_export_started=False,full_teacher_scientific_acceptance=False)));raise SystemExit(0)
assert sys.argv[1]=='manifest'
def identity(f):
 s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
files=[]
for f in sorted(out.rglob('*')):
 assert not f.is_symlink()
 if f.is_dir():continue
 assert f.is_file();before=identity(f);h=hashlib.sha256()
 with f.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 assert identity(f)==before
 files.append(dict(name=str(f.relative_to(out)),bytes=before[2],sha256=h.hexdigest(),source_identity=before))
assert files and len(files)<=4096
byname={s['name']:s for s in files};assert len(byname)==len(files)
virtual=Path('/Volumes/Data/test/recover-before-fuse/terminal-collection-output/attempt-once')
for s in receipt['downloaded_artifacts'].values():
 n=str(Path(s['path']).relative_to(virtual));assert byname[n]['bytes']==s['bytes'] and byname[n]['sha256']==s['sha256']
manifest=dict(kind='teacher3407_original_completed_collector_export_v1',task_id=receipt['task_id'],source_root=str(out),destination_virtual_root=str(virtual),files=files,files_count=len(files),total_bytes=sum(s['bytes'] for s in files),original_collector_exit_SHA256=hashlib.sha256(end.read_bytes()).hexdigest(),full_teacher_scientific_acceptance=False)
text=json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\n'
with (root/'export-source-manifest.json').open('x') as f:f.write(text)
print(json.dumps(dict(ready=True,manifest_text=text,manifest_bytes=len(text.encode()),manifest_sha256=hashlib.sha256(text.encode()).hexdigest())))
'''
SEND=r'''
from pathlib import Path
import sys,json,hashlib
root=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl');raw=(root/'export-source-manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==sys.argv[1]
m=json.loads(raw);out=root/'terminal-output-parent/attempt-once';assert m['source_root']==str(out)
def identity(f):
 s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
for s in m['files']:
 f=out/s['name'];assert f.is_file() and not f.is_symlink() and identity(f)==s['source_identity']
 remaining=s['bytes']
 with f.open('rb') as stream:
  while remaining:
   block=stream.read(min(4*1024**2,remaining));assert block;sys.stdout.buffer.write(block);remaining-=len(block)
  assert not stream.read(1)
 assert identity(f)==s['source_identity']
sys.stdout.buffer.flush()
'''
VERIFY=r'''
import sys,hashlib
source=sys.argv[1];assert hashlib.sha256(source.encode()).hexdigest()=='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'
ns={'__name__':'pinned_SHA_only_helper'};exec(compile(source,'remote_stdin_sha_readonly.py','exec'),ns)
import json
print(json.dumps(ns['verify_stream'](sys.stdin.buffer,int(sys.argv[2]),sys.argv[3])))
'''

def safe_name(name):
    assert isinstance(name,str) and name and '\\' not in name
    p=PurePosixPath(name)
    assert not p.is_absolute() and '..' not in p.parts and '.' not in p.parts
    assert str(p)==name and name not in ['.','..']
    return Path(name)

def receive(stream,manifest,out):
    files=manifest['files'];names=[s['name'] for s in files]
    assert type(manifest['files_count']) is int
    assert files and len(names)==len(set(names))==manifest['files_count']
    for s in files:
        safe_name(s['name']);assert type(s['bytes']) is int and s['bytes']>=0
    assert not out.exists() and not any(q.is_symlink() for q in (out,*out.parents));out.mkdir(parents=True)
    for s in files:
        dest=out/safe_name(s['name']);dest.parent.mkdir(parents=True,exist_ok=True)
        assert not any(q.is_symlink() for q in (dest,*dest.parents))
        remaining=s['bytes']
        with dest.open('xb') as f:
            while remaining:
                block=stream.read(min(4*1024**2,remaining));assert block;f.write(block);remaining-=len(block)
        assert dest.stat().st_size==s['bytes']
    assert not stream.read(1),'Unexpected trailing transport bytes'
    return sorted(names)

def ssh(code,*args):
    return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)+''.join(' '+shlex.quote(str(a)) for a in args)]

def metadata(mode):
    r=subprocess.run(ssh(META,mode),capture_output=True,text=True,timeout=180)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)

def identity(path):
    s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def verify_saved(path,size,digest,helper):
    before=identity(path)
    assert before[2]==size and not any(q.is_symlink() for q in (path,*path.parents))
    with path.open('rb') as stream:
        r=subprocess.run(ssh(VERIFY,helper,size,digest),stdin=stream,capture_output=True,text=True)
    assert identity(path)==before and r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    assert result['bytes']==size and result['sha256']==digest and result['exact_EOF'] is True
    return result

def execute_export():
    with (P/'export-local-once-request.json').open('x') as f:json.dump(dict(source_root=ROOT,destination=str(DEST),automatic_retry=False),f)
    assert not DEST.exists()
    m=metadata('manifest');manifest=json.loads(m['manifest_text'])
    assert manifest['task_id']=='18abed2123c14d63ac411ec7ea6ba611' and manifest['destination_virtual_root']==str(DEST)
    assert shutil.disk_usage(B).free > manifest['total_bytes'] + 8*1024**3, 'Preserve external disk reserve; no payload copied'
    proof=P/'terminal-output-export-once';proof.mkdir()
    manifest_path=proof/'source-manifest.json';manifest_path.write_text(m['manifest_text'])
    with (proof/'sender.stderr.log').open('xb') as errors:
        proc=subprocess.Popen(ssh(SEND,m['manifest_sha256']),stdout=subprocess.PIPE,stderr=errors)
        try:
            receive(proc.stdout,manifest,DEST)
        finally:
            proc.stdout.close()
            code=proc.wait()
            with (proof/'sender-exit.json').open('x') as f:json.dump(dict(exit=code,automatic_retry=False),f)
    assert code==0,'Sender failed: preserve all partial files; do not retry automatically'
    helper=(P.parent/'remote_stdin_sha_readonly.py').read_text()
    manifest_check=verify_saved(manifest_path,m['manifest_bytes'],m['manifest_sha256'],helper)
    checks={}
    with (proof/'saved-file-SHA-progress.jsonl').open('x') as journal:
        for s in manifest['files']:
            checks[s['name']]=verify_saved(DEST/safe_name(s['name']),s['bytes'],s['sha256'],helper)
            journal.write(json.dumps(dict(name=s['name'],**checks[s['name']]))+'\n');journal.flush()
    result=dict(task_id=manifest['task_id'],source_manifest_SHA256=m['manifest_sha256'],source_manifest_saved_SHA_check=manifest_check,all_files_saved_and_streamed_back_SHA_verified_on112=True,files_count=manifest['files_count'],total_bytes=manifest['total_bytes'],all_file_checks=checks,Mac_SHA_or_oracle_computation=False,source_data_deleted=False,full_teacher_scientific_acceptance=False,priority_training_admitted=False)
    with (proof/'complete-remote-collected-output-readback.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='all_file_checks'}))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');a=ap.parse_args()
    status=metadata('check')
    if not a.execute or not status['ready']:
        print(json.dumps(dict(status,actual_export_started=False)));raise SystemExit(0)
    try:
        execute_export()
    except BaseException as exc:
        with (P/'export-failure-preserved.json').open('x') as f:
            json.dump(dict(error_type=type(exc).__name__,error=str(exc),automatic_retry=False,
                           partial_files_and_markers_preserved=True,source_data_deleted=False),f,indent=2)
        raise
