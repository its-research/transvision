"""Read-only discovery-clock audit; no output/state/GT recomputation or retry."""
from pathlib import Path
from collections import Counter
import sqlite3,hashlib,json,datetime,time
B=Path('/Volumes/Data/test/recover-before-fuse')
R=B/'seed1337-frozen-ROI235-conditional-diagnostics-20261025'
SCREEN=B/'seed1337-all-declared-recovery-ROI-screen-20261025'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
 return h.hexdigest()
def main():
 assert not __import__('sys').flags.optimize
 out=R/'all235-discovery-clock-readonly-audit.json';assert not out.exists()
 assert sha(SCREEN/'protocol-ROI-screen-summary.json')=='f94a5e6f100a459eaaab163085d191dff9bf5c8428febdd57cd20f8a60b352de'
 assert sha(SCREEN/'candidates.jsonl')=='9b59a04f9543280cc0b4a82ec0c17c206e4256fbb3fb31399674ca67c646c2fe'
 summary=json.loads((SCREEN/'protocol-ROI-screen-summary.json').read_bytes())
 chosen=[json.loads(line) for line in (SCREEN/'candidates.jsonl').read_text().splitlines() if json.loads(line)['eligible_visible_identity_count']>0]
 assert len(chosen)==235
 specs={r['sequence']:r for r in summary['screened_sequence_databases']};rows=[];sources=[];started=time.monotonic()
 for sid in sorted({r['sequence'] for r in chosen}):
  spec=specs[sid];path=Path(spec['path']);assert sha(path)==spec['sha256']
  db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True);db.execute('PRAGMA query_only=ON');assert db.execute('PRAGMA query_only').fetchone()[0]==1
  for candidate in [r for r in chosen if r['sequence']==sid]:
   ordinal,component=candidate['event_ordinal'],candidate['component'];assert type(component) is int and component>0
   pred,audit=db.execute('SELECT prediction,audit FROM events WHERE ordinal=?',(ordinal,)).fetchone();pred,audit=json.loads(pred),json.loads(audit)
   previous=json.loads(db.execute('SELECT prediction FROM events WHERE ordinal=?',(candidate['previous_component_event_ordinal'],)).fetchone()[0])
   current=next(r for r in audit['components'] if r['component']==component)
   assert pred['commit_sha256']==candidate['prediction_commit'] and pred['frame_id']==candidate['frame_id']
   rec=next(r for r in current['recovery_events'] if r['previous_component']==component)
   assert not rec['previously_discovered'] and rec['previously_unexpanded'] and rec['predecessor_handle']==candidate['original_candidate_predecessor'] and rec['output_handle']==current['output_handle']
   old=db.execute(f'SELECT decision_us FROM pc{component}_discovered WHERE h=?',(rec['predecessor_handle'],)).fetchone()
   now=db.execute(f'SELECT decision_us FROM pc{component}_discovered WHERE h=?',(current['output_handle'],)).fetchone()
   previous_clock,clock=previous['decision_timestamp_us'],pred['decision_timestamp_us'];assert previous_clock<clock
   assert old is None or old[0]>previous_clock
   relation='absent' if now is None else 'after_current' if now[0]>clock else 'at_or_before_current'
   old_extra_would_pass=now is None or previous_clock<now[0]<=clock
   rows.append(dict(sequence=sid,event=ordinal,component=component,previous_decision_us=previous_clock,current_decision_us=clock,old_projected_handle=rec['predecessor_handle'],old_discovery_us=None if old is None else old[0],current_output_handle=current['output_handle'],current_output_search_discovery_us=None if now is None else now[0],current_output_search_discovery_relation=relation,extra_current_clock_assertion_would_pass=old_extra_would_pass,original_old_discovery_predicate_passed=True))
  assert db.total_changes==0;db.close();assert sha(path)==spec['sha256'];sources.append(dict(path=str(path),sha256=spec['sha256'],before_after_SHA_passed=True))
  print(json.dumps(dict(stage='readonly_discovery_clock_sequence_complete',sequence=sid,completed_candidates=len(rows),total=235)),flush=True)
 assert len(rows)==235
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),program=str(Path(__file__)),program_sha256=sha(Path(__file__)),scope='Clock-table semantics only for235 fixed protocol-eligible saved-history candidate components; no output/GT recomputation',candidates=235,databases=sources,rows=rows,current_search_discovery_relations=dict(Counter(r['current_output_search_discovery_relation'] for r in rows)),extra_assertion_failure_count=sum(not r['extra_current_clock_assertion_would_pass'] for r in rows),all_original_old_discovery_predicates_passed=True,teacher_modified=False,production_sources_modified=False,failed_diagnostic_retried=False,full235_output_comparison_accepted=False,wall_seconds=time.monotonic()-started)
 with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('rows','databases')}),flush=True)
if __name__=='__main__':main()
