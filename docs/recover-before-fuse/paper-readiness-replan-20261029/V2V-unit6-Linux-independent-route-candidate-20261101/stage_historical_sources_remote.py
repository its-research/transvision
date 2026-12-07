"""112-only, once-authorized historical source staging; no numerical execution."""
from pathlib import Path
import datetime,hashlib,json,os,shutil,subprocess,sys
from historical_archive_stream import verify_archive_member

B=Path('/Volumes/Data/test/recover-before-fuse')
ROOT=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101')
REQUEST='V2V_unit6_Linux_historical_qualification_source_stage_once'

def digest(path):
 h=hashlib.sha256();count=0
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):count+=len(block);h.update(block)
 return count,h.hexdigest()

def resource_gate():
 active=subprocess.check_output(['docker','ps','-q'],text=True).split()
 assert not active, 'Hold until active112 containers finish; do not stop them'
 mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')}
 assert mem['MemAvailable']>1667805184+8*1024**3
 assert shutil.disk_usage('/dev/shm').free>1667805184+64*1024**2
 return dict(at=datetime.datetime.now().astimezone().isoformat(),MemAvailable=mem['MemAvailable'],shm_free=shutil.disk_usage('/dev/shm').free,active_container_count=0)

def validate_manifest(m):
 assert m['request_id']==REQUEST
 assert m['archive']['bytes']==285917529
 assert m['archive']['sha256']=='94d2f042d2550814136522e983a74861380b2de81f9522d0fe980f558713a2f4'
 assert m['database']['bytes']==1667805184
 assert m['database']['sha256']=='439eb4dc5e38dded28512bc986d9633e9c58274af625a6889315d0e0f4b27dc4'
 assert m['database']['member']=='complete-unit-0000/replay/sequence-0.sqlite'
 assert len(m['files'])==13 and len({r['path'] for r in m['files']})==13
 for r in m['files']:
  p=Path(r['path']);assert p.is_relative_to(B) and '..' not in p.parts
  assert type(r['bytes']) is int and 0<r['bytes']<24*1024**2
  assert len(r['sha256'])==64 and all(c in '0123456789abcdef' for c in r['sha256'])
 assert m['numeric_or_model_execution'] is False
 assert m['original_source_deleted'] is False

def exact(source,n):
 remaining=n
 while remaining:
  block=source.read(min(1024**2,remaining));assert block,'Early EOF'
  remaining-=len(block);yield block

def main():
 p=json.loads(sys.stdin.buffer.readline());m=p['manifest'];validate_manifest(m)
 grant=bytes.fromhex(p['authorization_hex'])
 assert hashlib.sha256(grant).hexdigest()==p['authorization_sha256']
 g=json.loads(grant);assert g['request_id']==REQUEST and g['approved'] is True and g['max_attempts']==1
 assert g['manifest_sha256']==hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert digest(Path(__file__))[1]==g['remote_entry_sha256']
 assert digest(Path(__file__).with_name('historical_archive_stream.py'))[1]==g['archive_reader_sha256']
 admission=resource_gate()
 attempt=ROOT/'historical-source-stage-once-20261101';attempt.mkdir()
 (attempt/'authorization.json').write_bytes(grant)
 (attempt/'manifest.json').write_text(json.dumps(m,indent=2))
 (attempt/'admission.json').write_text(json.dumps(admission,indent=2))
 reports=[]
 try:
  for row in m['files']:
   target=ROOT/'namespace'/Path(row['path']).relative_to(B)
   target.parent.mkdir(parents=True,exist_ok=True)
   present=target.exists()
   if present:assert digest(target)==(row['bytes'],row['sha256'])
   h=hashlib.sha256();total=0
   f=None if present else target.open('xb')
   try:
    for block in exact(sys.stdin.buffer,row['bytes']):
     h.update(block);total+=len(block)
     if f is not None:assert f.write(block)==len(block)
   finally:
    if f is not None:f.close()
   assert (total,h.hexdigest())==(row['bytes'],row['sha256'])
   assert digest(target)==(row['bytes'],row['sha256'])
   reports.append(dict(**row,reused_existing=present,complete_SHA_and_disk_readback=True))
  shm=Path('/dev/shm/rbf-unit6-historical-source-20261101');shm.mkdir()
  replay=shm/'replay';replay.mkdir();target=replay/'sequence-0.sqlite'
  with target.open('xb') as out:
   proof=verify_archive_member(sys.stdin.buffer,out,archive_bytes=m['archive']['bytes'],archive_sha=m['archive']['sha256'],member_name=m['database']['member'],member_bytes=m['database']['bytes'],member_sha=m['database']['sha256'])
   out.flush();os.fsync(out.fileno())
  assert sys.stdin.buffer.read(1)==b'', 'Unexpected transport trailing bytes'
  assert digest(target)==(m['database']['bytes'],m['database']['sha256'])
  result=dict(at=datetime.datetime.now().astimezone().isoformat(),files=reports,archive_and_member=proof,actual_database=str(target),readonly_replay_mount_source=str(replay),numeric_or_model_executed=False,Mac_computation=False,original_sources_deleted=False,automatic_retry=False,full_Linux_route_qualified=False)
  (attempt/'complete-source-stage.json').write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)
 except BaseException as e:
  (attempt/'failed.json').write_text(json.dumps(dict(type=type(e).__name__,message=str(e),completed_files=reports,automatic_retry=False)))
  raise

if __name__=='__main__':main()
