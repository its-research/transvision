"""Read-only digest sharing measurement on the failed unit's last committed DB.

Digest equality does not prove semantic equivalence across component memberships
and cannot be used to decrease the frozen logical prefix capacity count.
"""
from pathlib import Path
from datetime import datetime
import hashlib,json,sqlite3,time
B=Path('/Volumes/Data/test/recover-before-fuse/V2V-unit5-failed-partial-readonly-analysis-20261028T1350');dbpath=B/'original-committed-state.sqlite';out=B/'committed-prefix-digest-sharing-readonly.json'
assert not out.exists() and dbpath.stat().st_size==1223376896
expected='ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(4*1024**2),b''):h.update(x)
 return h.hexdigest()
assert sha(dbpath)==expected
started=time.monotonic();db=sqlite3.connect(dbpath.as_uri()+'?mode=ro&immutable=1',uri=True)
try:
 cats=db.execute('SELECT component,live FROM component_catalog ORDER BY component').fetchall();assert len(cats)==258
 live=set();arch=set();rows={'live':0,'archived':0};roots={'live':0,'archived':0}
 for component,is_live in cats:
  assert type(component) is int and 1<=component<=258 and is_live in (0,1)
  key='live' if is_live else 'archived';seen=live if is_live else arch
  for handle,digest in db.execute(f'SELECT h,sha FROM pc{component}_prefixes'):
   assert type(digest) is str and len(digest)==64
   rows[key]+=1;roots[key]+=handle==0;seen.add(digest)
 assert rows['live']==35333 and rows['archived']==935361
 result={'at':datetime.now().astimezone().isoformat(),'database_sha256':expected,'rows':rows,'root_rows':roots,'unique_digests':{'live':len(live),'archived':len(arch),'both':len(live & arch),'union':len(live | arch)},'duplicate_digest_rows_within_category':{'live':rows['live']-len(live),'archived':rows['archived']-len(arch)},'digest_equality_not_full_identity_or_state_equality':True,'source_digest_omits_global_component_membership':True,'logical_original_prefix_cap_count_unchanged':True,'physical_space_saved_not_measured':True,'no_numerical_replay':True,'source_database_unmodified':True,'elapsed_seconds':time.monotonic()-started}
finally:db.close()
assert sha(dbpath)==expected
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'counts':result['rows'],'unique_digests':result['unique_digests'],'logical_cap_unchanged':True}))
