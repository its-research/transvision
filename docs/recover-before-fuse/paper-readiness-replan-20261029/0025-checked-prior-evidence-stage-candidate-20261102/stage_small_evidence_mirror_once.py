"""One-shot exact evidence mirror; requires separate manifest-specific transfer grant.
Mac transports bytes only. SHA/EOF, counters, resource gates and copies run on112.
Does not execute any original scientific reader or create database placeholders.
"""
from pathlib import Path
import argparse,base64,datetime,json,shlex,subprocess,sys
if sys.flags.optimize:
 raise RuntimeError('Evidence transport requires all original assertions enabled')
HERE=Path(__file__).absolute().parent
SHA='58c964019abdf472b13a7751eb4d6d16d00c3efaaee1ec16da29673654916d65'
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,shutil,datetime,os,stat
if sys.flags.optimize:
 raise RuntimeError('Evidence transport requires all original assertions enabled')
header=json.loads(sys.stdin.buffer.readline());raw=base64.b64decode(header['manifest'],validate=True)
assert hashlib.sha256(raw).hexdigest()==header['expected_manifest_sha256']=='58c964019abdf472b13a7751eb4d6d16d00c3efaaee1ec16da29673654916d65'
p=json.loads(raw);a=header['authorization'];assert a['kind']=='explicit_teacher1337_checked_prior_evidence_Mac_to112_once' and a['manifest_sha256']==header['expected_manifest_sha256'] and a['approved'] is True and a['human_reply']
base=Path(p['original_virtual_base']);root=Path(p['remote_owned_root']);assert str(root)=='/home/lbin/rbf0025-checked-prior-evidence-stage-20261102' and not root.exists()
rows=p['existing112']+p['Mac_to112'];seen=set()
for row in rows:
 r=row['reference'];q=Path(r['path']);assert q.is_absolute() and '..' not in q.parts and not q.name.endswith(('.sqlite','.sqlite.gz','.sqlite.xz'));q.relative_to(base);assert str(q) not in seen;seen.add(str(q));assert isinstance(r['bytes'],int) and r['bytes']>=0
required=sum(row['reference']['bytes'] for row in rows)
assert shutil.disk_usage(root.parent).free>required+2*1024**3
root.mkdir();(root/'manifest.json').write_bytes(raw);(root/'authorization.json').write_text(json.dumps(a,indent=2));(root/'attempt-start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),manifest_sha256=header['expected_manifest_sha256'],automatic_retry=False)))
verified=[]
def saved_readback(dst,r):
 before=dst.stat();assert stat.S_ISREG(before.st_mode) and not any(x.is_symlink() for x in (dst,*dst.parents)) and before.st_size==r['bytes']
 h=hashlib.sha256();remaining=r['bytes']
 with dst.open('rb') as stored:
  while remaining:
   block=stored.read(min(1024*1024,remaining))
   if not block:raise EOFError('saved source shorter than registered size')
   h.update(block);remaining-=len(block)
  assert stored.read(1)==b'', 'saved source longer than registered size'
 after=dst.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 assert h.hexdigest()==r['sha256'], 'saved source SHA mismatch: '+r['path']
def receive(stream,r):
 dst=root/'mirror'/Path(r['path']).relative_to(base);dst.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();remaining=r['bytes']
 with dst.open('xb') as out:
  while remaining:
   block=stream.read(min(1024*1024,remaining))
   if not block:raise EOFError('source shorter than registered size')
   out.write(block);h.update(block);remaining-=len(block)
  out.flush();os.fsync(out.fileno())
 assert h.hexdigest()==r['sha256'],r['path']
 saved_readback(dst,r)
 verified.append(dict(reference=r,mirrored_path=str(dst),complete_SHA_verified_on112=True,saved_file_complete_SHA_and_exact_EOF_readback_on112=True))
try:
 for row in p['existing112']:
  source=Path(row['existing112_path']);before=source.stat();assert stat.S_ISREG(before.st_mode) and not any(x.is_symlink() for x in (source,*source.parents)) and before.st_size==row['reference']['bytes']
  with source.open('rb') as f:
   receive(f,row['reference']);assert f.read(1)==b''
  after=source.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 for row in p['Mac_to112']:receive(sys.stdin.buffer,row['reference'])
 assert sys.stdin.buffer.read(1)==b'', 'extra stream bytes'
 for row in verified:saved_readback(Path(row['mirrored_path']),row['reference'])
 result=dict(kind='teacher1337_checked_prior_exact_mirror_receipt_v1',at=datetime.datetime.now().astimezone().isoformat(),manifest_sha256=header['expected_manifest_sha256'],files=verified,file_count=len(verified),file_bytes=required,all_complete_SHA_and_exact_EOF_passed=True,all_saved_files_SHA_rechecked_after_whole_transfer=True,original_database_bodies_transferred=False,original_reader_or_model_executed=False,original_large_database_new_SHA_claimed=False,full_teacher_qualified=False)
 receipt=(json.dumps(result,indent=2)+'\n').encode();(root/'receipt.json').write_bytes(receipt)
 assert (root/'receipt.json').read_bytes()==receipt
 print(json.dumps(dict(status='source_evidence_mirror_only_complete',receipt=str(root/'receipt.json'),receipt_bytes=len(receipt),receipt_SHA256=hashlib.sha256(receipt).hexdigest(),file_count=len(verified),file_bytes=required,all_saved_files_SHA_readback_passed=True,full_teacher_qualified=False)))
except BaseException as e:
 (root/'failure.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),type=type(e).__name__,message=str(e),complete_files=len(verified),automatic_retry=False)));raise
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--authorization',type=Path);args=ap.parse_args()
 if not args.execute:
  print(json.dumps(dict(prepared_only=True,manifest_sha256=SHA,transfer_started=False,explicit_manifest_specific_authorization_required=True)));return
 assert args.authorization is not None
 auth=json.loads(args.authorization.read_text());assert auth['kind']=='explicit_teacher1337_checked_prior_evidence_Mac_to112_once' and auth['approved'] is True and auth['manifest_sha256']==SHA and auth['human_reply']
 manifest=(HERE/'small-evidence-mirror-manifest.json').read_bytes();p=json.loads(manifest)
 marker=HERE/'small-evidence-mirror-actual-once-request.json';assert not marker.exists()
 for row in p['Mac_to112']:
  source=Path(row['reference']['path']);assert source.is_file() and not any(x.is_symlink() for x in (source,*source.parents)) and source.stat().st_size==row['reference']['bytes']
 with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),authorization_file=str(args.authorization),manifest_sha256=SHA,automatic_retry=False),f,indent=2)
 child=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 error=None
 try:
  child.stdin.write((json.dumps(dict(manifest=base64.b64encode(manifest).decode(),expected_manifest_sha256=SHA,authorization=auth))+'\n').encode());child.stdin.flush()
  for row in p['Mac_to112']:
   source=Path(row['reference']['path']);before=source.stat()
   with source.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):child.stdin.write(block)
   after=source.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 except BaseException as e:error=dict(type=type(e).__name__,message=str(e))
 finally:
  try:child.stdin.close()
  except BrokenPipeError:pass
 child.stdin=None;stdout,stderr=child.communicate()
 result=dict(exit=child.returncode,stdout=stdout.decode(),stderr=stderr.decode(),local_transport_error=error,Mac_SHA_performed=False,automatic_retry=False)
 with (HERE/'small-evidence-mirror-actual-execution.json').open('x') as f:json.dump(result,f,indent=2)
 assert child.returncode==0 and error is None,result
 print(result['stdout'])
if __name__=='__main__':main()
