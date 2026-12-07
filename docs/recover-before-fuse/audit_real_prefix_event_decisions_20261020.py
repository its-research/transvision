import json,pathlib,hashlib,sqlite3,datetime
root=pathlib.Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407')
source=pathlib.Path('docs/recover-before-fuse/F-real-prefix-witness-candidate-ledger-20261020.json');data=json.loads(source.read_text());rows=[];bindings=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
for seq in sorted({x['sequence'] for x in data['candidates']}):
 receipts=list(root.glob(f'rank*-unpack/rank-*/{seq}/receipt.json'));assert len(receipts)==1
 r=receipts[0];info=json.loads(r.read_text())['databases'][seq];db=r.parent/info['path'];assert db.resolve().is_relative_to(r.parent.resolve())
 assert not any(pathlib.Path(str(db)+s).exists() for s in ['-journal','-wal','-shm'])
 before=sha(db);assert before==info['sha256']
 with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as c:
  for x in data['candidates']:
   if x['sequence']!=seq:continue
   assert before==x['main_database_sha256']
   eid,pred,audit=c.execute('select event_id,prediction,audit from events where ordinal=?',(x['event_ordinal'],)).fetchone();a=json.loads(audit)
   components=[v for v in a['components'] if v['component']==x['current_component']];assert len(components)==1
   v=components[0];assert v['output_handle']==x['output_handle'];assert eid.endswith(x['frame'])
   rows.append(dict(sequence=seq,event_ordinal=x['event_ordinal'],event_id=eid,component=x['current_component'],previous_component=x['previous_component'],output_handle=v['output_handle'],output_sha256=v['output_sha256'],decision=v['decision'],resource_limited=v['resource_limited'],prediction_sha256=hashlib.sha256(pred).hexdigest(),audit_sha256=hashlib.sha256(audit).hexdigest()))
 after=sha(db);assert after==before
 bindings.append(dict(sequence=seq,database=str(db),bytes=db.stat().st_size,sha256_before=before,sha256_after=after,receipt_sha256=sha(r)))
 print(seq,'verified',flush=True)
out=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=str(source.resolve()),source_sha256=sha(source),database_bindings=bindings,candidates=rows,records=len(rows),complete_action_search_records=sum(r['decision']['action_search_complete'] for r in rows),unique_component_events=len({(r['sequence'],r['event_ordinal'],r['component']) for r in rows}),scope='Readback of stored event decisions from original byte-qualified databases; existing independent aggregate action reports supply separate oracle evidence. No counterfactual replay or physical-benefit acceptance.',causal_recovery_benefit_accepted=False)
p=pathlib.Path('docs/recover-before-fuse/F-real-prefix-event-decision-readback-20261020.json');assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ['database_bindings','candidates']})
