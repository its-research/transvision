import pathlib,json,hashlib,sqlite3,tarfile,datetime,importlib.util
R=pathlib.Path('docs/recover-before-fuse/recovery-off-3407-failed-output-readback-20261011');S=pathlib.Path('docs/recover-before-fuse/F-real-prefix-event-decision-readback-20261020.json');d=json.loads(S.read_text());reg=json.loads((R/'registered-byte-readback.json').read_text());expected=json.loads((R/'restricted-action-prefix-summary.json').read_text());out=[];bindings=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
oracle=pathlib.Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004/decoder_capacity.py')
assert sha(oracle)=='2f05714726a48280f64bdb559a330e1fb3582cf33d58d51ffc7a7a2e82c3d6cc'
spec=importlib.util.spec_from_file_location('frozen_decoder',oracle);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def problem(db,summary):
 cid=summary['component'];assert type(cid) is int
 n=summary['nodes'];slots=list(db.execute(f'SELECT source,frame FROM pc{cid}_observations ORDER BY i'))[:n]
 support=[[] for _ in slots]
 for i,p in db.execute(f'SELECT i,p FROM pc{cid}_potentials WHERE i < ? ORDER BY i,p',(n,)):support[i].append(p)
 prefixes={h:(p,depth,choice) for h,p,depth,choice in db.execute(f'SELECT h,parent,depth,choice FROM pc{cid}_prefixes')}
 active=tuple(mod.path_from_prefixes(prefixes,r['handle']) for r in summary['active'])
 action=mod.path_from_prefixes(prefixes,summary['output_handle'])
 return tuple(tuple(r) for r in support),slots,active,tuple(r['log_weight'] for r in summary['active']),action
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
  support,slots,active,weights,action=problem(main,x);osupport,oslots,oactive,oweights,oaction=problem(off,y)
  assert support==osupport and slots==oslots and x['decision_indices']==y['decision_indices']
  labels,probabilities,marginal,previous,bound=mod.make_problem(support,slots,active,weights,tuple(x['decision_indices']))
  risk_main=bound(mod.legal_roots(action,support,slots));risk_off=bound(mod.legal_roots(oaction,support,slots))
  mod.close(risk_main,x['decision']['conditional_risk'])
  _,_,_,_,off_bound=mod.make_problem(support,slots,oactive,oweights,tuple(y['decision_indices']))
  off_risk_off=off_bound(mod.legal_roots(oaction,support,slots));off_risk_main=off_bound(mod.legal_roots(action,support,slots));mod.close(off_risk_off,y['decision']['conditional_risk'])
  out.append(dict(sequence=row['sequence'],event_ordinal=key[0],component=key[1],event_id=ma[0],main_audit_sha256=hashlib.sha256(ma[2]).hexdigest(),off_audit_sha256=hashlib.sha256(oa[2]).hexdigest(),event_prediction_bytes_equal=ma[1]==oa[1],component_output_class_equal=x['output_sha256']==y['output_sha256'],decision_indices_equal=x['decision_indices']==y['decision_indices'],active_class_hashes_equal=sorted(v['sha256'] for v in x['active'])==sorted(v['sha256'] for v in y['active']),main_decision=x['decision'],off_decision=y['decision'],common_raw_support_verified=True,main_posterior_risks={'main_action':risk_main,'off_action':risk_off,'off_minus_main':risk_off-risk_main},off_posterior_risks={'main_action':off_risk_main,'off_action':off_risk_off,'off_minus_main':off_risk_off-off_risk_main},main_active_classes=len(active),off_active_classes=len(oactive)))
 main.close();off.close();assert sha(mainpath)==bind['sha256_after'];bindings.append(dict(sequence=bind['sequence'],archive_sha256=item['sha256'],database_sha256=dbsha,archived_sidecars=journals,transaction_recovery_performed=False));print(bind['sequence'],flush=True)
p=pathlib.Path('docs/recover-before-fuse/F-real-prefix-common-posterior-risk-20261020.json');assert not p.exists();result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),main_readback_sha256=sha(S),off_bindings=bindings,events=out,oracle_sha256=sha(oracle),scope='Both actions evaluated under each fixed retained posterior separately using common immutable raw legal support and identical loss indices. Conditional diagnostic only; not full posterior, intervention replay, physical benefit or journal transaction acceptance.',causal_benefit_accepted=False);p.write_text(json.dumps(result,indent=2)+'\n');print('pairs',len(out),'class differences',sum(not x['component_output_class_equal'] for x in out),'active differences',sum(not x['active_class_hashes_equal'] for x in out))
