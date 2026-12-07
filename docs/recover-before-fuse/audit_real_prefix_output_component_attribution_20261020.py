import pathlib,json,hashlib,sqlite3,tarfile,datetime
R=pathlib.Path('docs/recover-before-fuse/recovery-off-3407-failed-output-readback-20261011');S=pathlib.Path('docs/recover-before-fuse/F-real-prefix-event-decision-readback-20261020.json');d=json.loads(S.read_text());reg=json.loads((R/'registered-byte-readback.json').read_text());expected=json.loads((R/'restricted-action-prefix-summary.json').read_text());out=[];bindings=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
for rank,bind in enumerate(d['database_bindings']):
 item=reg['artifacts'][rank];p=pathlib.Path(item['path']);assert sha(p)==item['sha256'];assert p.stat().st_size==item['bytes']
 with tarfile.open(p) as t:
  members=[m for m in t.getmembers() if m.isfile() and m.name.endswith('.sqlite')];assert len(members)==1
  raw=t.extractfile(members[0]).read();dbsha=hashlib.sha256(raw).hexdigest();assert dbsha==expected['ranks'][rank]['result']['database_sha256']
  journals=[m.name for m in t.getmembers() if m.name.endswith(('-journal','-wal','-shm'))]
 off=sqlite3.connect(':memory:');off.deserialize(raw);del raw;off.execute('pragma query_only=ON')
 mainpath=pathlib.Path(bind['database']);assert sha(mainpath)==bind['sha256_after'];main=sqlite3.connect(mainpath.as_uri()+'?mode=ro&immutable=1',uri=True)
 seen=set()
 for row in d['candidates']:
  if row['sequence']!=bind['sequence']:continue
  key=(row['event_ordinal'],row['component'])
  if key in seen:continue
  seen.add(key);ma=main.execute('select event_id,prediction,audit from events where ordinal=?',(key[0],)).fetchone();oa=off.execute('select event_id,prediction,audit from events where ordinal=?',(key[0],)).fetchone();assert ma[0]==oa[0]==row['event_id'];assert hashlib.sha256(ma[2]).hexdigest()==row['audit_sha256']
  a,b=json.loads(ma[2]),json.loads(oa[2]);ac=[v for v in a['components'] if v['component']==key[1]];bc=[v for v in b['components'] if v['component']==key[1]];assert len(ac)==len(bc)==1;x,y=ac[0],bc[0]
  def track_owners(db,audit,prediction):
   owners={}
   for component in audit['components']:
    cid=component['component'];assert type(cid) is int
    for i,node in db.execute(f'SELECT i,node_id FROM pc{cid}_observations WHERE i < ?',(component['nodes'],)):
     tid=row['sequence']+':'+hashlib.sha256(json.dumps(['forest-birth',node],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:24]
     assert tid not in owners;owners[tid]=cid
   predictions={v['track_id']:v for v in json.loads(prediction)['predictions']};assert all(tid in owners for tid in predictions)
   return owners,predictions
  mo,mp=track_owners(main,a,ma[1]);oo,op=track_owners(off,b,oa[1]);differences=[]
  for tid in sorted(set(mp)|set(op)):
   if mp.get(tid)!=op.get(tid):differences.append(dict(track_id=tid,main_present=tid in mp,off_present=tid in op,main_component=mo.get(tid),off_component=oo.get(tid),main_mean=mp.get(tid,{}).get('mean'),off_mean=op.get(tid,{}).get('mean')))
  out.append(dict(sequence=row['sequence'],event_ordinal=key[0],component=key[1],event_id=ma[0],main_audit_sha256=hashlib.sha256(ma[2]).hexdigest(),off_audit_sha256=hashlib.sha256(oa[2]).hexdigest(),event_prediction_bytes_equal=ma[1]==oa[1],component_output_class_equal=x['output_sha256']==y['output_sha256'],decision_indices_equal=x['decision_indices']==y['decision_indices'],active_class_hashes_equal=sorted(v['sha256'] for v in x['active'])==sorted(v['sha256'] for v in y['active']),main_decision=x['decision'],off_decision=y['decision'],prediction_differences=differences))
 main.close();off.close();assert sha(mainpath)==bind['sha256_after'];bindings.append(dict(sequence=bind['sequence'],archive_sha256=item['sha256'],database_sha256=dbsha,archived_sidecars=journals,transaction_recovery_performed=False));print(bind['sequence'],flush=True)
p=pathlib.Path('docs/recover-before-fuse/F-real-prefix-output-component-attribution-20261020.json');assert not p.exists();result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),main_readback_sha256=sha(S),off_bindings=bindings,events=out,scope='Failure-selected sealed prefix comparison only. Archived SQLite bytes deserialized read-only without journal recovery; not transaction acceptance or controlled same-support counterfactual.',causal_benefit_accepted=False);p.write_text(json.dumps(result,indent=2)+'\n');print('pairs',len(out),'class differences',sum(not x['component_output_class_equal'] for x in out),'active differences',sum(not x['active_class_hashes_equal'] for x in out))
