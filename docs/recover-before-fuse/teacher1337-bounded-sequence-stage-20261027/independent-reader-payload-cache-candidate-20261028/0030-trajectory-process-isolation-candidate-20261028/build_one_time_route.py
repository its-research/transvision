"""Derive candidate controls from the previously authorized 0030 route; no staging."""
from pathlib import Path
import hashlib
P=Path(__file__).resolve().parent;O=P.parent/'first0030-complete-numeric-preparation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=O/'control_first0030_once.py';s=source.read_text()
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
replace('Explicitly authorized first0030 stage/preflight/numeric attempt; never retry failures.','Explicitly authorized isolated-trajectory 0030 stage/preflight/numeric attempt; never retry failures.')
replace("ROOT='/home/lbin/rbf-original1337-first0030-cache-numeric-20261028'","ROOT='/home/lbin/rbf-original1337-0030-trajectory-isolation-20261028'")
replace("assert manifest['sequence']=='0030' and len(manifest['files'])==18","assert manifest['sequence']=='0030' and manifest['kind']=='0030_isolated_trajectory_source_candidate_manifest_v1' and len(manifest['files'])==20")
replace("needed=1246150656+8*1024**3+(manifest['total_bytes'] if mode in ('stage','resources') else 0)","needed=1246150656+8*1024**3+(manifest['possible_transfer_bytes_without_large_duplicate'] if mode in ('stage','resources') else 0)")
replace("assert auth['scope'] in ('original1337_first0030_full_independent_numeric_once','original1337_first0030_stage_and_source_preflight_once')","assert auth['scope']=='original1337_0030_isolated_trajectory_full_retry_once'")
replace("assert auth['scope']=='original1337_first0030_full_independent_numeric_once' and auth['execution_count']==1","assert auth['scope']=='original1337_0030_isolated_trajectory_full_retry_once' and auth['execution_count']==1")
old="""  with dest.open('xb') as f:
   while remaining:
    b=stream.read(min(4*1024**2,remaining));assert b,'Truncated source stage';remaining-=len(b);h.update(b);f.write(b)
  assert h.hexdigest()==spec['sha256'] and sha(dest)==spec['sha256']
"""
new="""  if spec['name']=='sample/sequence-0.compact.sqlite.gz':
   source=Path('/home/lbin/rbf-original1337-first0030-cache-numeric-20261028/sample/sequence-0.compact.sqlite.gz')
   assert source.is_file() and not any(x.is_symlink() for x in (source,*source.parents))
   before=source.stat();assert before.st_size==spec['bytes'] and before.st_uid==os.getuid()==1000 and before.st_dev==root.stat().st_dev
   assert sha(source)==spec['sha256']
   os.link(source,dest,follow_symlinks=False)
   after=dest.stat();assert (after.st_dev,after.st_ino)==(before.st_dev,before.st_ino) and sha(dest)==spec['sha256']
  else:
   with dest.open('xb') as f:
    while remaining:
     b=stream.read(min(4*1024**2,remaining));assert b,'Truncated source stage';remaining-=len(b);h.update(b);f.write(b)
   assert h.hexdigest()==spec['sha256'] and sha(dest)==spec['sha256']
"""
replace(old,new)
replace("verified_files=18,\n  verified_bytes=manifest['total_bytes'],all_source_bytes_SHA_read_back=True,numeric_started=False,automatic_retry=False)","verified_files=20,\n  verified_bytes=manifest['total_bytes'],streamed_bytes=manifest['possible_transfer_bytes_without_large_duplicate'],\n  compact_input_reused_by_sha_checked_hardlink=True,all_source_bytes_SHA_read_back=True,numeric_started=False,automatic_retry=False)")
replace("['/job/preflight_first0030_complete_cache_candidate.py',sha(contract)]","['/job/preflight_isolated_0030.py',sha(contract)]")
replace("['/job/run_first0030_complete_cache_candidate.py','--contract','/job/'+contract.name", "['/job/run_first0030_isolated_trajectory_candidate.py','--contract','/job/'+contract.name")
replace("manifest_path=HERE/'source-stage-manifest.json'","manifest_path=HERE/'candidate-source-stage-manifest.json'")
old_stream="""    for spec in manifest['files']:
     with Path(spec['source']).open('rb') as source:
      for block in iter(lambda:source.read(4*1024**2),b''):proc.stdin.write(block)
"""
new_stream="""    for spec in manifest['files']:
     if spec['name']=='sample/sequence-0.compact.sqlite.gz':continue
     with Path(spec['source']).open('rb') as source:
      for block in iter(lambda:source.read(4*1024**2),b''):proc.stdin.write(block)
"""
replace(old_stream,new_stream)
replace("""  auth=json.loads(a.authorization.read_bytes());assert auth['approved'] and auth['direct_human_reply_received']
  assert auth['stage_manifest_SHA']==sha(manifest_path);payload['authorization']=auth
""","""  auth=json.loads(a.authorization.read_bytes());assert auth['approved'] and auth['direct_human_reply_received']
  assert auth['scope']=='original1337_0030_isolated_trajectory_full_retry_once'
  assert auth['stage_count']==auth['source_preflight_count']==auth['execution_count']==1
  assert auth['preserve_current_tasks'] and auth['semantic_ATOL_RTOL']==[1e-8,1e-8] and auth['factor_ATOL_RTOL']==[1e-4,1e-4]
  assert auth['stage_manifest_SHA']==sha(manifest_path);payload['authorization']=auth
""")
compile(s,'control_isolated_0030_once.py','exec')
with (P/'control_isolated_0030_once.py').open('x') as f:f.write(s)
print('control_sha256',sha(P/'control_isolated_0030_once.py'))
