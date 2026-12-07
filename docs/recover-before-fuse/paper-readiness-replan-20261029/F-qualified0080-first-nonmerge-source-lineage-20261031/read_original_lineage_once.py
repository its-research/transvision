"""Read a pre-GT deterministic source witness; no oracle/model/counterfactual."""
from pathlib import Path
import datetime,hashlib,json,sqlite3,time
P=Path(__file__).resolve().parent;ROOT=P.parent
COL=ROOT/'teacher1337-first0080-terminal-collection-20261031T0203'
STORAGE=ROOT/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0080'

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def pin(f):f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=sha_bytes(b))
def identity(f):s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def main():
 start=time.monotonic();assert not (P/'source-lineage-readback.json').exists()
 proof=json.loads((COL/'first0080-complete-source-target-factor-readback.json').read_bytes());rp=Path(proof['target_report']);assert pin(rp)['sha256']==proof['target_report_SHA']
 audit=json.loads((COL/'independent-original-receipt-audit.json').read_bytes());assert audit['collection_metadata_audit_passed'] and audit['sequence']=='0080'
 r=json.loads(rp.read_bytes());n=r['numeric'];assert r['unchanged_six_oracles_complete'] and proof['original_six_numeric_oracles_passed'] and proof['events']==145 and proof['factor_rows']==3218
 all_cases=n['structure']['recoveries'];assert len(all_cases)==n['structure']['output_class_recoveries_verified']==10
 cohort=sorted(all_cases,key=lambda c:(c['event_ordinal'],c['current_component'],c['output_handle']))
 selected=next(c for c in cohort if not c['merge_projection'] and not c['expired_output_only'] and not c['previously_discovered'])
 assert selected['event_ordinal']==10 and selected['previous_component']==selected['current_component']==41
 bound=json.loads((STORAGE/'complete-storage-qualified-followup.json').read_bytes());dbfile=STORAGE/'attempt-once/sequence0080.compact.sqlite';before=identity(dbfile)
 assert bound['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and before==bound['qualified_file_stat_identities'][str(dbfile)]
 assert bound['compact_SHA']==r['compact_database_sha256'] and bound['original_source_SHA']==r['original_database_sha256']
 db=sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True);db.execute('PRAGMA query_only=ON')
 rows={};events={}
 for ordinal,event_id,request,prediction,raw in db.execute('SELECT ordinal,event_id,request,prediction,audit FROM events WHERE ordinal IN(9,10) ORDER BY ordinal'):
  a=json.loads(raw);c=next(v for v in a['components'] if v['component']==41)
  assert a['event_id']==event_id and a['prediction_sha256']==sha_bytes(prediction)
  rows[ordinal]=(a,c,raw);events[ordinal]=dict(event_id=event_id,request_digest_or_opaque_text=request,prediction_bytes=len(prediction),prediction_sha256=sha_bytes(prediction),audit_bytes=len(raw),audit_sha256=sha_bytes(raw),component=c,rescored_rows=a['rescored_rows'],cumulative_factor_SHA=a['factor_rows_sha256'])
 prev,pc,prevraw=rows[9];cur,cc,curraw=rows[10]
 assert cur['previous_audit_sha256']==sha_bytes(prevraw)
 assert not cc['merge_restart'] and cc['predecessors']==[41] and cc['output_handle']==selected['output_handle']==667
 rec=next(x for x in cc['recovery_events'] if x['output_handle']==667)
 assert rec['predecessor_handle']==selected['predecessor_handle']==654 and not rec['previously_discovered'] and rec['previously_unexpanded']
 assert cc['decision']['action_search_complete'] and cc['decision']['action_space']=='all_supported_legal_histories' and not cc['decision']['empty_loss_scope']
 def walk(h):
  found=[];seen=set()
  while True:
   assert h not in seen;seen.add(h)
   row=db.execute('SELECT h,parent,depth,root,sha FROM pc41_prefixes WHERE h=?',(h,)).fetchone();assert row is not None;found.append(row)
   if row[1] is None:break
   h=row[1]
  found.reverse();depths=[x[2] for x in found];assert depths==list(range(len(found)))
  return found
 def sql_walk(h):
  return db.execute('WITH RECURSIVE chain(h,parent,depth,root,sha) AS (SELECT h,parent,depth,root,sha FROM pc41_prefixes WHERE h=? UNION ALL SELECT p.h,p.parent,p.depth,p.root,p.sha FROM pc41_prefixes p JOIN chain c ON p.h=c.parent) SELECT * FROM chain ORDER BY depth',(h,)).fetchall()
 handles=[654,667]+[x['handle'] for x in pc['active']];paths={h:walk(h) for h in handles}
 assert all(paths[h]==sql_walk(h) for h in handles)
 roots=lambda h:[row[3] for row in paths[h] if row[2]>0]
 assert len(roots(654))==pc['nodes']==175 and len(roots(667))==cc['nodes']==188 and roots(667)[:175]==roots(654)
 assert all(roots(654)!=roots(x['handle']) for x in pc['active'])
 ancestors={row[0] for row in paths[654]};regions=[x for x in pc['frontier'] if x['handle'] in ancestors]
 assert len(regions)==1;region=regions[0];assert region['region_sha256']==selected['prior_residual_region_sha256']
 for exclusion in region['excluded_leaves']:
  h=exclusion['handle'];paths.setdefault(h,walk(h));assert roots(h)!=roots(654)
 assert db.execute('SELECT decision_us FROM pc41_discovered WHERE h=654').fetchone() is None
 assert db.execute('SELECT decision_us FROM pc41_discovered WHERE h=667').fetchone()==(selected['decision_us'],)
 assert paths[667][-1][4]==cc['output_sha256']
 assert cur['rescored_rows']==0 and prev['rescored_rows']==0
 db.close();assert identity(dbfile)==before
 out=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='qualified0080_first_nonmerge_recovered_output_class_original_source_lineage_v1',source_task=proof.get('source_task','da292c8e4a084b689f8b1daedbc42cbd'),sequence='0080',seed=1337,source_collection=pin(COL/'first0080-complete-source-target-factor-readback.json'),source_report=pin(rp),independent_report_audit=pin(COL/'independent-original-receipt-audit.json'),storage_source=pin(STORAGE/'complete-storage-qualified-followup.json'),compact_database_SHA=bound['compact_SHA'],compact_stat_identity_before_after=before,full_database_SHA_not_repeated_stat_identity_anchored=True,all10_source_witnesses_retained=cohort,deterministic_selection_rule='lowest(event_ordinal,current_component,output_handle) among original witnesses with no merge, no expiry-only output, and not previously discovered; no GT or quality selection',selected=selected,previous_event=events[9],current_event=events[10],prior_covering_residual_region=region,integer_root_paths={str(k):v for k,v in paths.items()},independent_SQL_parent_paths_equal=True,recovered_projection_roots_equal_first175_current_output_roots=True,recovered_projection_not_any_previous_active_class=True,recovered_projection_in_unique_previous_residual_region_after_exclusions=True,recovered_projection_not_previously_discovered=True,current_returned_output_handle_is_recovered_class=True,current_action_legality_and_states_inherited_only_from_complete0080_six_oracle_report=True,new_state_factor_or_posterior_numeric_recomputation=False,new_counterfactual_or_full_replay=False,same_prestate_recovery_off_effect_proven=False,GT_quality_gain_proven=False,no_new_GT_or_test_reads=True,ten_cases_not_added_to_original42_proxy_cohort=True,no_new_scientific_qualification=True,full_F_or_K_or_A_K_complete=False,wall_seconds=time.monotonic()-start)
 with (P/'source-lineage-readback.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(dict(path=str(P/'source-lineage-readback.json'),selected_event=10,component=41,previous_nodes=175,current_nodes=188,independent_SQL_paths_equal=True,counterfactual_or_GT_claim=False,wall_seconds=out['wall_seconds'])))
if __name__=='__main__':main()
