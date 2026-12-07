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
target='0001:6313b4a356a5c02076c1f2d9';result={}
for name,c in [('main',main),('off',off)]:
 predraw,auditraw=c.execute('select prediction,audit from events where ordinal=8').fetchone();pred=json.loads(predraw);audit=json.loads(auditraw);candidates=[]
 for candidate in audit['components']:
  cid=candidate['component'];assert type(cid) is int
  obs=list(c.execute(f'select i,node_id from pc{cid}_observations where i < ? order by i',(candidate['nodes'],)))
  if any('0001:'+hashlib.sha256(json.dumps(['forest-birth',node],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]==target for i,node in obs):candidates.append((candidate,obs))
 assert len(candidates)==1;comp,observations=candidates[0];cid=comp['component'];n=comp['nodes']
 roots=[]
 for i,node in observations:
  tid='0001:'+hashlib.sha256(json.dumps(['forest-birth',node],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:24]
  if tid==target:roots.append((i,node))
 assert len(roots)==1;root,node=roots[0];h=comp['output_handle'];path=[]
 while h:
  parent,choice=c.execute(f'select parent,choice from pc{cid}_prefixes where h=?',(h,)).fetchone();path.append(choice);h=parent
 path.reverse();labels=[]
 for i,parent in enumerate(path):labels.append(i if parent==-1 else labels[parent])
 assert len(labels)==n
 output=[x for x in pred['predictions'] if x['track_id']==target];assert len(output)==(1 if name=='main' else 0)
 result[name]={'prediction_sha256':hashlib.sha256(predraw).hexdigest(),'audit_sha256':hashlib.sha256(auditraw).hexdigest(),'root_local_index':root,'root_node':node,'selected_branch_members':[observations[i][1] for i,label in enumerate(labels) if label==root],'target_prediction':output[0] if output else None,'component':cid,'candidate_recovery_component':23,'output_handle':comp['output_handle']}
main.close();off.close();assert sha(p)==b['sha256_after']
gtpath=r/'sealed-prefix-GT-geometric-comparison.json';g=json.loads(gtpath.read_text());e=next(e for s in g['results'] if s['sequence']=='0001' for e in s['events'] if e['event']==8)
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sequence':'0001','event':8,'frame':'000219','main_database_sha256':b['sha256_after'],'off_archive_sha256':reg['sha256'],'predictions':result,'existing_GT_record':e,'existing_GT_report_sha256':sha(gtpath),'scope':'Fresh branch-member and emitted prediction readback plus historical geometric GT record; GT matching not rerun, no single-recovery intervention or formal metric claim.','causal_benefit_accepted':False}
f=base/'F-real-case-0001-000219-output-lineage-20261020.json';assert not f.exists();f.write_text(json.dumps(out,indent=2)+'\n');print({k:{'members':len(v['selected_branch_members']),'mean':v['target_prediction']['mean'][:3] if v['target_prediction'] else None} for k,v in result.items()})
