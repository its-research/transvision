"""Independent cloud bytes and Decimal re-evaluation; never imports production."""
import datetime,decimal,hashlib,importlib.util,json,math
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session

R=Path('/Volumes/Data/test/recover-before-fuse');D=Path(__file__).parent
dispatch=json.loads((R/'receipts/stage2-production-vs-exact-matrix-dispatch-20261001.json').read_text())
t=Task.get_task(task_id=dispatch['task_id']);assert str(t.status)=='completed', 'only completed can be accepted'
assert t.get_last_iteration()==192
assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==dispatch['source_sha256']
assert set(t.artifacts)=={'production-vs-exact-matrix'}
out=R/'artifacts/stage2-production-vs-exact-matrix-20261001';out.mkdir(exist_ok=False)
a=t.artifacts['production-vs-exact-matrix'];url=a.url.replace('10.100.35.118:8081','10.100.34.118:8081')
with requests.get(url,headers={'Authorization':'Bearer '+Session().token},timeout=(10,120)) as response:
    response.raise_for_status();data=response.content
assert len(data)==a.size and hashlib.sha256(data).hexdigest()==a.hash
(out/'production-vs-exact-matrix.json').write_bytes(data)
x=json.loads(data);assert x['task_id']==t.id and x['bootstrap_sha256']==dispatch['source_sha256']
assert x['device']=='cpu' and x['worker_id']==t.data.last_worker and 'L40S' in x['worker_id']
assert x['case_count']==192 and x['snapshots']==1920 and not x['smoke_only']
matrix_path=R/'artifacts/stage2-broad-exact-matrix-l40-20260930/broad-exact-matrix-receipt.json'
assert hashlib.sha256(matrix_path.read_bytes()).hexdigest()==x['matrix_sha256']
cases=json.loads(matrix_path.read_text())['rows'];assert len(x['rows'])==len(cases)==192
oracle_path=R/'historical/live-audit-20260926/stage_two_exact_history_oracle.py'
assert hashlib.sha256(oracle_path.read_bytes()).hexdigest()==x['oracle_sha256']
spec=importlib.util.spec_from_file_location('only_independent_oracle',oracle_path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
margin=decimal.Decimal('1e-10');assert decimal.Decimal(x['numerical_margin'])==margin
checked=decisions=0
try:
 with decimal.localcontext() as context:
  context.prec=80
  for case,row in zip(cases,x['rows']):
   assert (row['seed'],row['index'],row['regime'],row['reference_sha256'])==(case['seed'],case['index'],case['regime'],case['reference_sha256'])
   reference=m.oracle(case['nodes']);ids=[n['node_id'] for n in case['nodes']];positions={v:i for i,v in enumerate(ids)}
   assert hashlib.sha256(json.dumps(reference,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==row['reference_sha256']
   probabilities={tuple(-1 if p is None else positions[p] for p in h['parents']):decimal.Decimal(h['probability_decimal']) for h in reference['history_probabilities']}
   roots={tuple(-1 if p is None else positions[p] for p in h['parents']):tuple(h['roots']) for h in reference['history_probabilities']}
   risks={tuple(a['action']):decimal.Decimal(a['risk_decimal']) for a in reference['legal_action_posteriors']}
   logz=decimal.Decimal(reference['log_partition_decimal']);best=decimal.Decimal(reference['bayes_risk_decimal'])
   assert [(s['width'],s['budget']) for s in row['snapshots']]==[(k,b) for k in (1,4) for b in (0,1,2,8,10000)]
   for s in row['snapshots']:
    active=list(map(tuple,s['active']));frontier=list(map(tuple,s['frontier']));cover=active+frontier
    assert len(set(cover))==len(cover) and len(active)<=s['width']
    assert all(h in probabilities for h in active)
    assert all(sum(h[:len(p)]==p for p in cover)==1 for h in probabilities)
    retained=sum((probabilities[h] for h in active),decimal.Decimal(0));omitted=1-retained
    assert abs(decimal.Decimal(s['exact_omitted_mass'])-omitted)<decimal.Decimal('1e-65')
    assert decimal.Decimal.from_float(s['production_eta_upper'])+margin>=omitted
    assert decimal.Decimal.from_float(s['production_log_z_upper'])+margin>=logz
    assert len(s['prefix_log_bound_slacks'])==len(cover)
    for p,slack in zip(cover,s['prefix_log_bound_slacks']):
     mass=sum((v for h,v in probabilities.items() if h[:len(p)]==p),decimal.Decimal(0));assert mass>0
     exact=logz+mass.ln();relax=decimal.Decimal(0)
     for i,node in enumerate(case['nodes']):
      options={-1 if c['parent_id'] is None else positions[c['parent_id']]:decimal.Decimal.from_float(float(c['log_potential'])) for c in node['choices']}
      relax+=options[p[i]] if i<len(p) else sum((v.exp() for v in options.values()),decimal.Decimal(0)).ln()
     recorded=exact+decimal.Decimal(slack)
     assert recorded+margin>=exact and abs(recorded-relax)<=margin
    assert [d['action_budget'] for d in s['decisions']]==[0,10000]
    for d in s['decisions']:
     p=d['production']
     if p['status']=='unresolved':assert not active;continue
     assert p['status']=='decoded' and active
     history=tuple(p['parents']);assert history in probabilities
     action=tuple(d['action']);assert action==roots[history]==tuple(ids[i] for i in p['roots'])
     risk=risks[action];regret=risk-best
     assert decimal.Decimal(d['exact_risk'])==risk and decimal.Decimal(d['exact_regret'])==regret
     assert regret<=decimal.Decimal.from_float(p['model_regret_upper_estimate'])+margin
     loss=sum((probabilities[h]*decimal.Decimal(sum(a!=b for a,b in zip(action,roots[h])))/max(1,len(ids)) for h in active),decimal.Decimal(0))/retained
     assert abs(decimal.Decimal.from_float(p['conditional_expected_loss'])-loss)<=margin
     decisions+=1
    checked+=1
 assert checked==1920
 receipt=dict(kind='stage2_production_vs_exact_matrix_independent_acceptance',task_id=t.id,artifact_sha256=a.hash,
              artifact_bytes=a.size,cases=192,snapshots=checked,decoded_decisions=decisions,
              source_sha256=dispatch['source_sha256'],acceptor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              independent_decimal_coverage_mass_bounds_and_regret_verified=True,numerical_margin=str(margin),
              numerical_interval_certificate=False,full_stage_two_complete=False,same_resource_baselines_complete=False,
              paper_performance_complete=False,checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (out/'acceptance.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
except BaseException as e:
 (out/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e),'snapshots_checked':checked,'accepted':False},indent=2)+'\n')
 raise
