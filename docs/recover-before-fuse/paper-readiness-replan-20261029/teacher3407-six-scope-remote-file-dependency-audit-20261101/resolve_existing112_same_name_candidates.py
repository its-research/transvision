"""Read-only narrow existing teacher dependency lookup; no payload transport."""
from pathlib import Path
import json,shlex,subprocess
HERE=Path(__file__).absolute().parent
prior=json.loads((HERE/'explicit-dependency-resolution-v2-on112.json').read_text())
REMOTE=r'''
from pathlib import Path
import json,sys,os,hashlib,datetime
p=json.load(sys.stdin);pending=p['not_resolved'];wanted={}
for row in pending:
 r=row['reference'];wanted.setdefault((Path(r['path']).name,r['bytes']),[]).append(r)
roots=[q for q in Path('/home/lbin').glob('rbf-teacher*') if q.is_dir() and '1337' not in q.name]
resolved={};candidates_seen=0;paths_seen=0;aborted=False
for root in roots:
 for current,dirs,files in os.walk(root,followlinks=False):
  dirs[:]=[d for d in dirs if not (Path(current)/d).is_symlink() and d not in ('__pycache__','.git','site-packages')]
  if len(Path(current).relative_to(root).parts)>=8:dirs[:]=[]
  for name in files:
   paths_seen+=1
   if paths_seen>100000:aborted=True;break
   if not any(k[0]==name for k in wanted):continue
   q=Path(current)/name
   if q.is_symlink():continue
   try:s=q.stat()
   except FileNotFoundError:continue
   refs=wanted.get((name,s.st_size),[])
   if not refs or all(r['path'] in resolved for r in refs):continue
   candidates_seen+=1;h=hashlib.sha256()
   with q.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
   after=q.stat()
   assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
   for r in refs:
    if h.hexdigest()==r['sha256']:resolved[r['path']]=dict(reference=r,existing112_path=str(q),complete_SHA_verified_on112=True)
  if aborted:break
 if aborted:break
remaining=[v for v in pending if v['reference']['path'] not in resolved]
print(json.dumps(dict(kind='read_only_existing112_teacher_dependency_same_name_resolution',at=datetime.datetime.now().astimezone().isoformat(),searched_roots=[str(q) for q in roots],directory_metadata_files_observed=paths_seen,bounded_scan_incomplete=aborted,candidate_files_hashed_on112=candidates_seen,newly_resolved=list(resolved.values()),newly_resolved_count=len(resolved),newly_resolved_bytes=sum(r['reference']['bytes'] for r in resolved.values()),remaining_count=len(remaining),remaining_bytes=sum(v['reference']['bytes'] for v in remaining),remaining=remaining,source_payload_transferred=False,Mac_SHA_or_oracle=False,full_teacher_accepted=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(prior),text=True,capture_output=True,timeout=90)
with (HERE/'existing112-additional-source-resolution-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
with (HERE/'existing112-additional-source-resolution.json').open('x') as f:f.write(r.stdout+'\n')
v=json.loads(r.stdout);print(json.dumps({k:x for k,x in v.items() if k not in ('remaining','newly_resolved','searched_roots')}))
