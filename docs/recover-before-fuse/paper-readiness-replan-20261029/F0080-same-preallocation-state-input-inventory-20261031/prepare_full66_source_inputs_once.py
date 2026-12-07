"""Read all source bytes required for a later independent66-step baseline, not run it."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3
P=Path(__file__).resolve().parent
PRIOR=P.parent/'F-qualified0080-first-nonmerge-source-lineage-20261031/typed-rescore-list-v4-preparation'
DECODER=P.parent/'teacher1337-first0080-terminal-collection-20261031T0203/readback/runtime/compact_teacher_reader.py'
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(f):f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=sha(b))
def identity(f):s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def main():
 assert not (P/'complete66-source-input-manifest.json').exists()
 inventory=json.loads((P/'source-bound-input-inventory.json').read_bytes());assert ref(P/'event10.audit.json')==inventory['raw_committed_event_payloads']['10/audit']
 audit=json.loads((P/'event10.audit.json').read_bytes());context=json.loads((P/'original-event10-initial-all-live-context.json').read_bytes());assert len(audit['allocation_trace'])==66
 lineage=json.loads((PRIOR/'source-lineage-readback.json').read_bytes());dbfile=Path(lineage['storage_source']['path']).parent/'attempt-once/sequence0080.compact.sqlite';before=identity(dbfile);assert before==inventory['database_stat_before_after']
 assert sha(DECODER.read_bytes())=='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
 spec=importlib.util.spec_from_file_location('qualified_full66_source_input_decoder',DECODER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 required=set(audit['initial_search_witnesses']['components'].values());labels=0
 for selection in audit['allocation_trace']:
  for c in selection['allocation_training']['candidates']:
   required.update([c['probe_witness']['before_sha256'],c['probe_witness']['after_sha256']]);labels+=1
 available={}
 for folder in ('initial-snapshot-inputs','selected-probe-source-inputs'):
  for f in (P/folder).glob('*.canonical.json'):available[sha(f.read_bytes())]=ref(f)
 out=P/'full66-source-only-inputs';out.mkdir(exist_ok=False);objects={};prefixes={};added=0;added_bytes=0
 db=sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True);db.execute('PRAGMA query_only=ON')
 try:
  for key in sorted(required):
   if key in available:objects[key]=available[key];continue
   raw=m.decode(db,key);assert sha(raw)==key;f=out/(key+'.canonical.json');f.write_bytes(raw);objects[key]=ref(f);added+=1;added_bytes+=len(raw)
  for summary in audit['components']:
   c=summary['component'];n=summary['prefix_nodes'];assert type(c) is int and c>=0 and type(n) is int and n>0
   rows=[]
   for row in db.execute(f'SELECT h,parent,depth,choice,root,previous_root,jumps,sha FROM pc{c}_prefixes WHERE h<? ORDER BY h',(n,)):
    rows.append([*row[:6],bytes(row[6]).decode(),row[7]])
   assert [r[0] for r in rows]==list(range(n)) and rows[summary['output_handle']][7]==summary['output_sha256']
   f=out/f'component{c}-committed-prefixes.json';f.write_text(json.dumps(rows,separators=(',',':'))+'\n');prefixes[str(c)]=ref(f)
 finally:db.close()
 assert identity(dbfile)==before
 for key,pin in objects.items():assert pin['sha256']==key and ref(pin['path'])==pin
 manifest=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='qualified0080_full66_preallocation_baseline_input_bytes_v1',source_inventory=ref(P/'source-bound-input-inventory.json'),source_collector=ref(Path(__file__)),original_decoder=ref(DECODER),same_preallocation_context=ref(P/'original-event10-initial-all-live-context.json'),original_full66_audit=ref(P/'event10.audit.json'),original_event_prediction=ref(P/'event10.prediction.json'),prior_event_audit=ref(P/'event9.audit.json'),qualified_source_lineage=inventory['source_lineage'],snapshot_objects=objects,final_committed_prefixes=prefixes,selected_allocation_steps=66,recorded_candidate_labels=labels,unique_snapshot_objects=len(objects),canonical_snapshot_bytes=sum(p['bytes'] for p in objects.values()),newly_materialized_unique_objects=added,newly_materialized_canonical_bytes=added_bytes,reused_snapshot_payload_objects=len(objects)-added,all_referenced_snapshot_SHA_and_final_prefix_slice_read_back=True,final_prefixes_only_through_current_event_summary_no_future_suffix=True,whole_database_stat_before_after=before,source_preallocation_boundary_not_full_previous_event_checkpoint=True,independent_numeric_oracle_or_model_or_counterfactual_executed=False,GT_or_test_read=False,new_whole_sequence_qualified=False,full_F_H_I_K_A_K_complete=False)
 with (P/'complete66-source-input-manifest.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(source_steps=66,labels=labels,snapshot_objects=len(objects),canonical_bytes=manifest['canonical_snapshot_bytes'],added_canonical_bytes=added_bytes,new_numeric_calls=0)))
if __name__=='__main__':main()
