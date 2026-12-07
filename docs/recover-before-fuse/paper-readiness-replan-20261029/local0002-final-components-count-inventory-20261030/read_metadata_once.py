"""Infer completed table counts from original callbacks; query only the last3 COUNTs.
A bounded read-only inventory, not a numerical oracle or a live resource restriction.
"""
from pathlib import Path
import datetime,hashlib,json,sqlite3,time
P=Path(__file__).resolve().parent
B=P.parent/'teacher3407-remaining19-first-attempts-20261029'
D=B/'sequence0002'

def ref(q):return dict(path=str(q.resolve()),bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest())
def identity(s):return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def main():
 now=datetime.datetime.now().astimezone();out=P/now.strftime('%Y%m%dT%H%M%S');out.mkdir()
 source=json.loads((D/'source-readback.json').read_bytes());database=Path(source['database']['path']);before=database.stat();assert before.st_size==7970537472==source['database']['bytes']
 raw=(D/'progress.jsonl').read_bytes();snapshot=out/'original-progress-snapshot.jsonl';snapshot.write_bytes(raw)
 completed=[]
 for line in raw.splitlines():
  row=json.loads(line)
  if row['stage']=='fresh_state' and 'component' in row['progress']:completed.append(row)
 assert completed and completed[-1]['progress']['component']==132,'Current case changed; inspect actual new log, do not guess'
 assert [r['progress']['component'] for r in completed]==list(range(1,133))
 counts=[];last=0
 for row in completed:
  n=row['progress']['states'];assert type(n) is int and n>=last
  counts.append(dict(component=row['progress']['component'],states=n-last,origin='difference_of_original_completed_component_callbacks'));last=n
 assert last==389861
 started=time.monotonic();db=sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True);queries=[]
 try:
  db.set_progress_handler(lambda:1 if time.monotonic()-started>3 else 0,1000)
  ids=[r[0] for r in db.execute('SELECT component FROM component_catalog ORDER BY component')];assert ids==list(range(1,136))
  for cid in ids[132:]:
   sql=f'SELECT COUNT(*) FROM pc{cid}_states';ops=[r[1] for r in db.execute('EXPLAIN '+sql)]
   assert 'Count' in ops and 'AggStep' not in ops,'Unexpected full aggregate plan'
   t=time.monotonic();n=db.execute(sql).fetchone()[0];assert type(n) is int and n>=0
   counts.append(dict(component=cid,states=n,origin='read_only_SQLite_Count_opcode'))
   queries.append(dict(query=sql,opcode_names=ops,wall_seconds=time.monotonic()-t,count=n))
 finally:db.close()
 assert identity(database.stat())==identity(before)
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0002',scope='state-count metadata only; not numerical acceptance',source_expected_database_sha256=source['database']['sha256'],database_bytes=before.st_size,source_readback_receipt=ref(D/'source-readback.json'),database_full_SHA_not_repeated=True,read_only_immutable=True,identity_before=identity(before),identity_after=identity(database.stat()),all_component_state_counts=counts,total_states=sum(r['states'] for r in counts),components=135,last_original_completed_component=132,original_completed_states=last,remaining_states_as_of_last_callback=sum(r['states'] for r in counts[132:]),remaining_components_as_of_last_callback=[r for r in counts[132:]],original_progress_snapshot=ref(snapshot),only3state_count_queries=queries,catalog_query_also_readonly=True,inventory_wall_seconds=time.monotonic()-started,no_original_prefix_observation_event_or_payload_scan=True,no_numerical_or_model_calls=True,live_process_or_sources_or_limits_modified=False,no_GPU_mask=True,new_scientific_acceptance=False,within_current_component_completed_states_unknown=True)
 proof=out/'read-only-count-proof.json';proof.write_text(json.dumps(result,indent=2)+'\n')
 dest=B/('sequence0002-state-count-denominator-'+now.strftime('%Y%m%dT%H%M%S')+'.json');dest.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(dict(inventory=ref(dest),total_states=result['total_states'],completed_states=last,remaining=counts[132:],inventory_wall_seconds=result['inventory_wall_seconds'],numeric_acceptance=False)))
if __name__=='__main__':main()
