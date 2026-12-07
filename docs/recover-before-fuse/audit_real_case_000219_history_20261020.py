import pathlib,sqlite3,json,hashlib,tarfile,datetime
base=pathlib.Path('docs/recover-before-fuse');paired=json.loads((base/'F-real-prefix-event-decision-readback-20261020.json').read_text());b=next(x for x in paired['database_bindings'] if x['sequence']=='0001');p=pathlib.Path(b['database']);
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
assert sha(p)==b['sha256_after'];main=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
r=base/'recovery-off-3407-failed-output-readback-20261011';reg=json.loads((r/'registered-byte-readback.json').read_text())['artifacts'][1];arc=pathlib.Path(reg['path']);assert sha(arc)==reg['sha256']
with tarfile.open(arc) as t:
 m=next(x for x in t.getmembers() if x.name.endswith('.sqlite'));raw=t.extractfile(m).read()
assert hashlib.sha256(raw).hexdigest()=='7dd42a21607def3753f2d39df3de7a14e7fdf0062f48c86f0b24307858f335e7';off=sqlite3.connect(':memory:');off.deserialize(raw);del raw;off.execute('pragma query_only=ON')
target='0001:6313b4a356a5c02076c1f2d9';records=[]
for ordinal in range(9):
 sides={}
 for name,c in [('main',main),('off',off)]:
  predraw,auditraw=c.execute('select prediction,audit from events where ordinal=?',(ordinal,)).fetchone();pred=json.loads(predraw);audit=json.loads(auditraw);found=[]
  for comp in audit['components']:
   cid=comp['component'];assert type(cid) is int
   obs=list(c.execute(f'select i,node_id from pc{cid}_observations where i < ? order by i',(comp['nodes'],)))
   roots=[i for i,node in obs if '0001:'+hashlib.sha256(json.dumps(['forest-birth',node],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]==target]
   if roots:found.append((comp,obs,roots))
  assert len(found)<=1
  side={'prediction_sha256':hashlib.sha256(predraw).hexdigest(),'audit_sha256':hashlib.sha256(auditraw).hexdigest(),'frame':pred['frame_id'],'target_predictions':[x for x in pred['predictions'] if x['track_id']==target],'component':None}
  if found:
   comp,obs,roots=found[0];assert len(roots)==1;root=roots[0];cid=comp['component'];h=comp['output_handle'];path=[]
   while h:
    parent,choice=c.execute(f'select parent,choice from pc{cid}_prefixes where h=?',(h,)).fetchone();path.append(choice);h=parent
   path.reverse();labels=[]
   for i,parent in enumerate(path):labels.append(i if parent==-1 else labels[parent])
   assert len(labels)==comp['nodes']
   side.update(component=cid,root_local_index=root,root_assigned_to=labels[root],root_node=obs[root][1],selected_root_members=[obs[i][1] for i,label in enumerate(labels) if label==root],root_component_predictions=[x for x in pred['predictions'] if x['track_id'] in {'0001:'+hashlib.sha256(json.dumps(['forest-birth',node],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24] for i,node in obs}],output_handle=comp['output_handle'],output_sha256=comp['output_sha256'],predecessors=comp['predecessors'],recovery_events=comp['recovery_events'])
  sides[name]=side
 records.append({'event':ordinal,**sides})
main.close();off.close();assert sha(p)==b['sha256_after']
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sequence':'0001','target_track':target,'main_database_sha256':b['sha256_after'],'off_archive_sha256':reg['sha256'],'events':records,'scope':'Fresh read-only event lineage from sealed database bytes. Off journal recovery not performed; no causal intervention or formal quality acceptance.','causal_benefit_accepted':False}
f=base/'F-real-case-0001-000219-history-20261020.json';assert not f.exists();f.write_text(json.dumps(out,indent=2)+'\n')
for r in records:print(r['event'],[(s,r[s]['component'],len(r[s]['target_predictions']),r[s].get('root_assigned_to'),len(r[s].get('selected_root_members',[]))) for s in ['main','off']])
