"""Exercise exact isolated-child collector assertions using synthetic reports."""
from pathlib import Path
from datetime import datetime
import copy,hashlib,json,tempfile,textwrap
P=Path(__file__).resolve().parent;collector=P/'collect_isolated_0030_once.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=collector.read_text();start=s.index(" child=json.loads((v/'trajectory-child-result.json').read_bytes())\n");end=s.index(" assert terminal['contract_sha256']",start);block=textwrap.dedent(s[start:end]);compile(block,'original_collector_child_assertions','exec')
checks=[]
with tempfile.TemporaryDirectory(prefix='fixture-collector-',dir=P) as temp:
 d=Path(temp);cp=d/'contract';cp.write_text('synthetic-contract');v=d/'verification';v.mkdir();c={'metadata':{'sources':{'sha256':'source-sha'}},'trajectory_isolation':{'worker_sha256':'worker-sha'}};report={'compact_database_sha256':'database-sha','numeric':{'targets':{'events':6,'synthetic':True}}}
 child={'kind':'original_complete_trajectory_isolated_v1','status':'completed','database_sha256':'database-sha','contract_sha256':sha(cp),'source_manifest_sha256':'source-sha','worker_sha256':'worker-sha','transport_open_count':1,'original_trajectory_invocations':1,'numerical_tolerances':[1e-8,1e-8],'oracle_result':{'events':6,'synthetic':True}}
 def evaluate(value):
  (v/'trajectory-child-result.json').write_text(json.dumps(value));exec(block,{'v':v,'report':report,'c':c,'cp':cp,'sha':sha,'json':json})
 evaluate(child);checks.append('matching_child_passes')
 mutations=[('kind','wrong'),('status','failed'),('database_sha256','wrong'),('contract_sha256','wrong'),('source_manifest_sha256','wrong'),('worker_sha256','wrong'),('transport_open_count',0),('original_trajectory_invocations',2),('numerical_tolerances',[1e-4,1e-4]),('oracle_result',{'events':7,'synthetic':True})]
 for key,value in mutations:
  bad=copy.deepcopy(child);bad[key]=value
  try:evaluate(bad)
  except AssertionError:pass
  else:raise AssertionError('collector accepted '+key)
  checks.append('reject_'+key)
assert len(checks)==11
out=P/'collector-child-gate-synthetic-controls.json'
with out.open('x') as f:json.dump({'at':datetime.now().astimezone().isoformat(),'checks':checks,'all_passed':True,'collector_sha256':sha(collector),'synthetic_only':True,'real_0030_not_executed':True},f,indent=2);f.write('\n')
print(json.dumps({'checks':len(checks),'path':str(out),'sha256':sha(out)}))
