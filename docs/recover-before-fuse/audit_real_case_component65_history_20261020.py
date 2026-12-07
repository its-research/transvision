import pathlib,sqlite3,json,hashlib,tarfile,datetime
base=pathlib.Path('docs/recover-before-fuse');paired=json.loads((base/'F-real-prefix-event-decision-readback-20261020.json').read_text());bnd=next(x for x in paired['database_bindings'] if x['sequence']=='0000');p=pathlib.Path(bnd['database']);
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
assert sha(p)==bnd['sha256_after'];main=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
r=base/'recovery-off-3407-failed-output-readback-20261011';reg=json.loads((r/'registered-byte-readback.json').read_text())['artifacts'][0];arc=pathlib.Path(reg['path']);assert sha(arc)==reg['sha256']
with tarfile.open(arc) as t:
 m=next(x for x in t.getmembers() if x.name.endswith('.sqlite'));raw=t.extractfile(m).read()
assert hashlib.sha256(raw).hexdigest()=='d69e04af598cffdadbde747da4dee1b3d5a2e3756b05ad420c6b73c56335b0ed';off=sqlite3.connect(':memory:');off.deserialize(raw);del raw;off.execute('pragma query_only=ON')
rows=[]
for ordinal in range(10):
 ma=main.execute('select prediction,audit from events where ordinal=?',(ordinal,)).fetchone();oa=off.execute('select prediction,audit from events where ordinal=?',(ordinal,)).fetchone();a,b=json.loads(ma[1]),json.loads(oa[1]);am={x['component']:x for x in a['components']};bm={x['component']:x for x in b['components']};assert am.keys()==bm.keys()
 components=[]
 for cid in sorted(am):
  x,y=am[cid],bm[cid]
  components.append(dict(component=cid,predecessors=x['predecessors'],output_equal=x['output_sha256']==y['output_sha256'],active_class_sets_equal=sorted(v['sha256'] for v in x['active'])==sorted(v['sha256'] for v in y['active']),main_recovery_events=x['recovery_events'],main_nodes=x['nodes'],off_nodes=y['nodes']))
 mp,op=json.loads(ma[0])['predictions'],json.loads(oa[0])['predictions'];rows.append(dict(event=ordinal,frame=json.loads(ma[0])['frame_id'],main_prediction_sha256=hashlib.sha256(ma[0]).hexdigest(),off_prediction_sha256=hashlib.sha256(oa[0]).hexdigest(),prediction_bytes_equal=ma[0]==oa[0],prediction_content_equal=mp==op,main_raw_prediction_count=len(mp),off_raw_prediction_count=len(op),components=components))
main.close();off.close();assert sha(p)==bnd['sha256_after']
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sequence':'0000','main_database_sha256':bnd['sha256_after'],'off_archive_sha256':reg['sha256'],'events':rows,'scope':'Original main and failed-off sealed byte timeline; no journal recovery, controlled intervention or formal quality acceptance.','causal_benefit_accepted':False}
f=base/'F-real-case-0000-component65-history-20261020.json';assert not f.exists();f.write_text(json.dumps(out,indent=2)+'\n')
for row in rows:print(row['event'],row['prediction_content_equal'],row['main_raw_prediction_count'],row['off_raw_prediction_count'],[(x['component'],x['predecessors']) for x in row['components'] if not x['output_equal']])
