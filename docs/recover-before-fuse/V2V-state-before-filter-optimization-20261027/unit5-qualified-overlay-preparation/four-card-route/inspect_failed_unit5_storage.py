"""Inspect the preserved failed unit's committed storage without replay or recovery."""
from pathlib import Path,PurePosixPath
import argparse,datetime,hashlib,json,shutil,sqlite3,tarfile,time
B=Path('/Volumes/Data/test/recover-before-fuse')
SRC=B/'V2V-unit5-four-card-complete-pipeline-20261028T0022'
ARCHIVE=SRC/'collection/failed-partial-unit.json'
ARCHIVE_SHA='288d6e9a5877c9ef8207f0df56ecdc75d3aff029bc7688e0eeb1ebc85d7dd793'
RUNTIME_SHA='8365c6b35fffba9d1989cb1b840d48003d79ef310393ed53a262a4736fb2e219'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.absolute()
 assert out.is_relative_to(B) and not any(p.is_symlink() for p in (out,*out.parents)) and not out.exists()
 proof=json.loads((SRC/'unit5-failed-all13-artifacts-final-SHA-readback.json').read_bytes())
 assert proof['production_status']=='failed' and proof['all13_registered_artifact_bytes_current_SHA_reread'] and proof['no_retry']
 assert ARCHIVE.stat().st_size==443426581 and sha(ARCHIVE)==ARCHIVE_SHA
 pins=proof['registered_artifacts'];assert pins['failed-partial-unit']['sha256']==ARCHIVE_SHA
 assert shutil.disk_usage(B).free > 60298336969+1223376896+5*1024**3
 out.mkdir();save(out/'inspection-started.json',{'at':datetime.datetime.now().astimezone().isoformat(),'archive_sha256':ARCHIVE_SHA,'original_archive_preserved':True,'numeric_replay':False,'automatic_retry':False})
 members={};small={};dbfile=out/'original-committed-state.sqlite'
 with tarfile.open(ARCHIVE,'r|gz') as tar:
  for m in tar:
   rel=PurePosixPath(m.name);assert rel.parts and not rel.is_absolute() and '..' not in rel.parts and '\\' not in m.name and m.name not in members
   assert m.isdir() or m.isfile();record={'type':'directory' if m.isdir() else 'file','bytes':m.size}
   if m.isfile():
    src=tar.extractfile(m);assert src is not None;h=hashlib.sha256();n=0;lines=0;last=None;bits=[]
    is_db=m.name=='complete-unit-0005/replay/sequence-0.sqlite';is_json=m.name.endswith('.json') and m.size<128*1024
    dst=dbfile.open('xb') if is_db else None
    try:
     for block in iter(lambda:src.read(4*1024**2),b''):
      h.update(block);n+=len(block)
      if m.name.endswith('.jsonl'):lines+=block.count(b'\n');last=block[-1:]
      if is_json:bits.append(block)
      if dst:dst.write(block)
    finally:
     if dst:dst.close()
    assert n==m.size;record['sha256']=h.hexdigest()
    if m.name.endswith('.jsonl'):record.update(complete_newline_records=lines,last_byte_newline=last==b'\n',line_counts_not_independent_acceptance=True)
    if is_json:small[m.name]=json.loads(b''.join(bits))
    if is_db:assert n==1223376896 and sha(dbfile)==record['sha256']
   members[m.name]=record
   print(json.dumps({'phase':'archive_member_read','name':m.name,'bytes':m.size}),flush=True)
 expected={'complete-unit-0005','complete-unit-0005/admission.json','complete-unit-0005/replay','complete-unit-0005/replay/audit.jsonl','complete-unit-0005/replay/failure.json','complete-unit-0005/replay/plan.json','complete-unit-0005/replay/predictions.jsonl','complete-unit-0005/replay/sequence-0.sqlite'}
 assert set(members)==expected and not any(n.endswith(('-journal','-wal','-shm')) for n in members)
 db=sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True)
 try:
  integrity=[r[0] for r in db.execute('PRAGMA integrity_check')];assert integrity==['ok']
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};state=meta['state'];config=meta['config']
  assert meta['sequence_id']=='testoutput_CAV_data_2022-03-17-11-02-23_1'
  count,first,last=db.execute('SELECT count(*),min(ordinal),max(ordinal) FROM events').fetchone();assert count==state['events'] and (count==0 or (first==0 and last==count-1))
  observations=db.execute('SELECT count(*) FROM observations').fetchone()[0];assert observations==state['n']
  head=None
  if count:
   event_id,pred,audit=db.execute('SELECT event_id,prediction,audit FROM events ORDER BY ordinal DESC LIMIT 1').fetchone();pred=json.loads(pred);audit=json.loads(audit)
   h=pred['commit_sha256'];assert hashlib.sha256(canonical({k:v for k,v in pred.items() if k!='commit_sha256'})).hexdigest()==h==state['prediction_sha256']
   assert hashlib.sha256(canonical(audit)).hexdigest()==state['audit_sha256']
   head={'ordinal':last,'event_id':event_id,'frame_id':pred['frame_id'],'prediction_commit_SHA':h,'audit_SHA':state['audit_sha256'],'factor_SHA_not_independently_recomputed':audit.get('factor_rows_sha256')}
  catalog=list(db.execute('SELECT component,live FROM component_catalog ORDER BY component'));assert len({c for c,_ in catalog})==len(catalog)
  prefix_total=0;frontier_total=0;detail=[]
  for component,live in catalog:
   assert type(component) is int and component>=0 and live in (0,1)
   prefixes=db.execute(f'SELECT count(*) FROM pc{component}_prefixes').fetchone()[0];prefix_total+=prefixes
   frontier=0
   if live:
    row=db.execute(f"SELECT v FROM pc{component}_meta WHERE k='state'").fetchone();assert row is not None
    state_component=json.loads(row[0]);frontier_list=state_component['frontier'];assert len(frontier_list)==len(set(frontier_list));frontier=len(frontier_list);frontier_total+=frontier
   detail.append({'component':component,'live':bool(live),'prefixes':prefixes,'frontier':frontier})
  max_prefix=config['max_total_prefix_nodes'];max_frontier=config['max_total_frontier']
  assert type(max_prefix) is int and type(max_frontier) is int
  result={'at':datetime.datetime.now().astimezone().isoformat(),'task_id':proof['task_id'],'sequence':meta['sequence_id'],'source_archive_SHA':ARCHIVE_SHA,'members':members,'failure_metadata':small.get('complete-unit-0005/replay/failure.json'),'plan_expected_events':small['complete-unit-0005/replay/plan.json']['expected_events'],'extracted_DB':str(dbfile),'extracted_DB_SHA':sha(dbfile),'database_integrity':'ok','archive_contains_SQLite_journal':False,'database_events':count,'last_committed_head':head,'observations':observations,'catalog_components':len(catalog),'live_components':sum(live for _,live in catalog),'committed_prefixes_all_components':prefix_total,'committed_live_frontier':frontier_total,'original_max_total_prefix_nodes':max_prefix,'original_max_total_frontier':max_frontier,'prefix_headroom_before_failed_transaction':max_prefix-prefix_total,'frontier_headroom_before_failed_transaction':max_frontier-frontier_total,'component_counts':detail,'counts_are_last_committed_snapshot_not_failure_in_memory':True,'guard_checks_prefix_OR_frontier':True,'which_limit_exceeded_during_failed_transaction_unproven':True,'no_failed_transaction_replayed':True,'factor_digest_not_independently_recomputed':True,'independent_numeric_accepted':False,'full81_accepted':False,'original_archive_and_failure_preserved':True,'no_resource_limits_changed':True,'existing_tasks_modified':False}
 finally:db.close()
 assert sha(ARCHIVE)==ARCHIVE_SHA and sha(dbfile)==members['complete-unit-0005/replay/sequence-0.sqlite']['sha256']
 save(out/'failed-unit5-storage-readonly-analysis.json',result)
 print(json.dumps({k:result[k] for k in ['database_events','observations','catalog_components','live_components','committed_prefixes_all_components','original_max_total_prefix_nodes','committed_live_frontier','original_max_total_frontier','prefix_headroom_before_failed_transaction','frontier_headroom_before_failed_transaction','last_committed_head','which_limit_exceeded_during_failed_transaction_unproven']}),flush=True)
if __name__=='__main__':main()
