import sqlite3,pathlib,json,hashlib,datetime
root=pathlib.Path('docs/recover-before-fuse');b=json.loads((root/'F-real-prefix-event-decision-readback-20261020.json').read_text())['database_bindings'][0];p=pathlib.Path(b['database'])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
assert sha(p)==b['sha256_after'];c=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True);rows=[];previous=0
for ordinal,event_id,request,predraw,auditraw in c.execute('select ordinal,event_id,request,prediction,audit from events where ordinal<10 order by ordinal'):
 pred,audit=json.loads(predraw),json.loads(auditraw);count=audit['observation_count'];obs=[json.loads(raw) for raw, in c.execute('select raw from observations where i>=? and i<? order by i',(previous,count))];assert len(obs)==audit['new_observations'];assert len(obs)==len(audit['appended_rows']);assert audit['rescored_rows']==[]
 payload=[pred['frame_id'],pred['box_reference_timestamp_us'],pred['decision_timestamp_us'],obs,audit['appended_rows'],audit['rescored_rows'],None,audit['cache_ingestion'],audit['scorer_binding']]
 actual=digest(payload);assert actual==request,(ordinal,actual,request)
 rows.append(dict(event=ordinal,event_id=event_id,frame=pred['frame_id'],request_sha256=request,reconstructed_request_sha256=actual,new_observations=len(obs),first_observation_index=previous,exclusive_end_observation_index=count,prediction_sha256=hashlib.sha256(predraw).hexdigest(),audit_sha256=hashlib.sha256(auditraw).hexdigest()));previous=count
c.close();assert sha(p)==b['sha256_after'];out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'database':str(p),'database_sha256':b['sha256_after'],'events':rows,'all_requests_exact':True,'scope':'Read-only reconstruction of original tracker call inputs; does not prove runtime replay parity or a restored snapshot.','replay_executed':False,'scientific_acceptance':False};f=root/'F-real-same-state-input-request-readback-20261020.json';assert not f.exists();f.write_text(json.dumps(out,indent=2)+'\n');print('all',len(rows),'requests exact',previous,'observations')
