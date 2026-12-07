"""Mac transports source bytes only; AST, SHA and synthetic checks execute on112."""
from pathlib import Path
import json,subprocess,shlex
H=Path(__file__).absolute().parent;P=H.parent
paths={'prior':P/'0035-first-single-pass-preparation-20261102/read0035_terminal_reports_remote.py','candidate':H/'read0050_terminal_reports_remote.py','original':P/'teacher1337-rank1-portable-full-entry-preparation-20261031/sequence0050/collect_first0050_once.py'}
code=r'''
import sys,json,hashlib,ast,copy,datetime
p=json.load(sys.stdin);sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert sha(p['prior'])=='eddbc21afe17b2cd1856a8527a65b1b54a94352834eeb7bf9400feeab45e0332'
old=ast.parse(p['prior']);new=ast.parse(p['candidate'])
mapping={'0035': '0050', 'b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118': 'd0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae', 'b1e003296f354696689a32f614f3035e8bb5aaa958744cb445bd546f903a7526': 'aa76e6c3a7abeebf3041dd28879e886fed51bdf2ca2520144fd0e6a0fd3f6334', 16137: 16748, 214: 514, 117: 169, 2119: 3895, 'first0035-complete-cache-candidate-contract.json': 'first0050-complete-cache-candidate-contract.json'}
class Swap(ast.NodeTransformer):
 def visit_Constant(self,n):
  if n.value in mapping:n.value=mapping[n.value]
  return n
# Docstrings are documentation only; preserve all executable statements.
for tree in [old,new]:
 for node in ast.walk(tree):
  if isinstance(node,(ast.Module,ast.FunctionDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body.pop(0)
old=Swap().visit(old)
assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False),'Executable AST changed beyond explicit sequence constants'
ns={'__name__':'reader_controls_only'};exec(compile(p['candidate'],'candidate.py','exec'),ns)
assert ns['POSTCHECK_SHA']=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
assert ns['ACCEPT_SHA']=='7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
original=ast.parse(p['original']);conditions=[ast.dump(x.test,include_attributes=False) for x in ast.walk(original) if isinstance(x,ast.Assert)]
fn=next(x for x in ast.parse(p['candidate']).body if isinstance(x,ast.FunctionDef) and x.name=='verify_numeric_records')
shared=[ast.dump(x.test,include_attributes=False) for x in ast.walk(fn) if isinstance(x,ast.Assert)]
# These six exact assertions are the frozen0035 report predicates, not a fresh implementation.
matched=[x for x in shared if x in conditions];assert len(matched)>=6,len(matched)
n={k:{'atol':1e-8,'rtol':1e-8} for k in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']};n['targets'].update(events=169);n['causal']={'observations':3895};n['runtime_raw_cache203_context'].update(complete_original_sequence=True,sequence_id='0050',seed=1337)
r={'unchanged_six_oracles_complete':True,'sequence_id':'0050','seed':1337,'original_database_sha256':ns['ORIGINAL_DB_SHA'],'compact_database_sha256':ns['COMPACT_DB_SHA'],'contract_sha256':'test'}
s={'all_raw_witness_SHA_pass':True,'witnesses':16748,'typed_tables':514};f={'sequence':'0050','original_database_SHA':r['original_database_sha256'],'factor_report':{'rows':3895,'atol':1e-4,'rtol':1e-4}}
def run(n,r,s,f):return ns['verify_numeric_records'](n,r,s,f,'test',lambda _:{'source_SHA':ns['ACCEPT_SHA']},{})
run(n,r,s,f);reject=0
cases=[(1,'unchanged_six_oracles_complete',False),(1,'sequence_id','0025'),(1,'seed',3407),(1,'original_database_sha256','bad'),(1,'compact_database_sha256','bad'),(1,'contract_sha256','bad'),(2,'witnesses',17086),(2,'typed_tables',358),(2,'all_raw_witness_SHA_pass',False),(3,'sequence','0025'),(3,'original_database_SHA','bad')]
for idx,key,value in cases:
 args=copy.deepcopy([n,r,s,f]);args[idx][key]=value
 try:run(*args)
 except AssertionError:reject+=1
 else:raise AssertionError('tamper passed '+key)
for section,key,value in [('targets','events',124),('causal','observations',2881),('action','atol',1e-7),('runtime_raw_cache203_context','complete_original_sequence',False)]:
 args=copy.deepcopy([n,r,s,f]);args[0][section][key]=value
 try:run(*args)
 except AssertionError:reject+=1
 else:raise AssertionError('tamper passed '+key)
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'candidate_SHA256':sha(p['candidate']),'unchanged_prior_reader_AST_except_sequence_constants':True,'original0050_exact_assertions_matched':len(matched),'synthetic_positive':True,'synthetic_tamper_rejections':reject,'real_numeric_reports_checked':False,'original7_and_registry_transport_join_still_required':True,'Mac_SHA_or_tests':False}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({k:v.read_text() for k,v in paths.items()}),text=True,capture_output=True,timeout=60)
with (H/'remote-reader-preparation-control-execution.json').open('x') as f:json.dump({'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
with (H/'remote-reader-preparation-controls.json').open('x') as f:f.write(r.stdout)
print(r.stdout)
