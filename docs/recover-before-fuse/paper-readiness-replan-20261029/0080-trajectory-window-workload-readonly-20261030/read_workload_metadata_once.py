"""Read source audit scalar counts for three25event windows; never replay a checker/model."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,sqlite3,time
P=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
S=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0080'

def ref(f):
 f=Path(f).resolve();b=f.read_bytes();return dict(path=str(f),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def identity(f):
 s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
prep=json.loads((S/'preparation.json').read_bytes());done=json.loads((S/'complete-storage-qualified-followup.json').read_bytes());pin=prep['database'];dbfile=Path(pin['path'])
assert prep['sequence']=='0080' and prep['events']==145 and pin['sha256']==done['original_source_SHA']
assert not any(x.is_symlink() for x in [dbfile,*dbfile.parents])
before=identity(dbfile);assert before==done['qualified_file_stat_identities'][str(dbfile)]
for ending in ['-wal','-journal','-shm']:assert not Path(str(dbfile)+ending).exists()
assert not (OUT/'workload-metadata.json').exists(),'Inspect this read-only attempt; no overwrite'
start=time.monotonic();rows=[];failure=None
con=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro',uri=True,timeout=1)
try:
 con.execute('PRAGMA query_only=ON')
 meta={k:json.loads(v) for k,v in con.execute("SELECT k,v FROM meta WHERE k IN ('state','sequence_id')")}
 assert meta['sequence_id']=='0080' and meta['state']['events']==145
 con.set_progress_handler(lambda:int(time.monotonic()-start>20),100)
 sql="SELECT ordinal,length(audit),json_extract(audit,'$.priority_feature_rows','$.total_prefix_nodes','$.search_steps','$.observation_count') FROM events WHERE ordinal>=0 AND ordinal<75 ORDER BY ordinal"
 for ordinal,size,scalar_values in con.execute(sql):
  labels,prefixes,steps,observations=json.loads(scalar_values)
  assert ordinal==len(rows) and all(type(v) is int and v>=0 for v in [labels,prefixes,steps,observations])
  rows.append(dict(ordinal=ordinal,audit_SQL_bytes=size,source_priority_labels=labels,source_committed_prefixes=prefixes,source_charged_steps=steps,source_observations=observations))
except sqlite3.OperationalError as e:failure=dict(type=type(e).__name__,error=str(e),partial_bounded_metadata_only=True)
finally:con.close()
assert identity(dbfile)==before
windows=[]
for lo in [0,25,50]:
 selected=[r for r in rows if lo<=r['ordinal']<lo+25]
 windows.append(dict(ordinals=[lo,lo+24],read_events=len(selected),source_priority_labels=sum(r['source_priority_labels'] for r in selected),source_charged_steps=sum(r['source_charged_steps'] for r in selected),source_committed_prefix_sum_across_events=sum(r['source_committed_prefixes'] for r in selected),max_source_committed_prefixes=max([r['source_committed_prefixes'] for r in selected],default=0),audit_SQL_bytes=sum(r['audit_SQL_bytes'] for r in selected)))
result=dict(at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),kind='original0080_producer_audit_scalar_workload_metadata_v1',entry=ref(__file__),source_database=dict(pin),source_identity_before_and_after=before,prior_full_original_SHA_receipt=ref(S/'complete-storage-qualified-followup.json'),large_database_full_SHA_not_repeated=True,SQL=sql,rows=rows,windows=windows,complete75_source_metadata_rows=len(rows)==75,diagnostic_wall_seconds=time.monotonic()-start,bounded_read_failure=failure,current_live_event_not_observed=True,producer_scalar_counts_not_independent_numerical_acceptance=True,source_prefix_sums_not_exact_checker_operation_counts=True,not_formal_same_resource_or_ETA_evidence=True,checker_oracle_model_or_event_replay_executed=False,live_tasks_or_resource_limits_changed=False,source_files_unchanged=True,goal_complete=False)
with (OUT/'workload-metadata.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({k:result[k] for k in ['at','windows','complete75_source_metadata_rows','diagnostic_wall_seconds','bounded_read_failure','current_live_event_not_observed']},ensure_ascii=False))
