"""Source editing only on Mac; candidate seals/AST checks are produced on112."""
from pathlib import Path
import subprocess,json,shlex
H=Path(__file__).absolute().parent;P=H.parent
payload={'inventory':(P/'collect0025_terminal_inventory_remote.py').read_text(),'controller':(P/'0025-stage-single-pass-transport-candidate-20261101/collect0025_single_pass_outputs_via112_once.py').read_text(),'grant':(H/'derived-existing-series-authorization.json').read_text(),'reader':(H/'read0035_terminal_reports_remote.py').read_text()}
code=r'''
import sys,json,hashlib,ast,datetime
p=json.load(sys.stdin);sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert sha(p['inventory'])=='bcfecfe07dddb1cdc0360d343bfa7de604f109980a2fad2c0c00740f828b0a54'
assert sha(p['reader'])=='eddbc21afe17b2cd1856a8527a65b1b54a94352834eeb7bf9400feeab45e0332'
g=json.loads(p['grant']);assert g['stage_count']==g['execution_count']==1
inventory=p['inventory'].replace('0025','0035').replace('rbf-original1337-first0035-cache-numeric-20261030','rbf-original1337-first0035-cache-numeric-20261031').replace('bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb','68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d').replace('d1aa9cd3c73f335d5ad41550deac9aa3363c8b4c02c7e282a702057d4a7d65ba',g['stage_manifest_SHA']).replace('935f9e7fefb0bacdfaf317896cd4eb297daefb4927433f1a4d901343d51d2fff',sha(p['reader']))
controller=p['controller'].replace('0025','0035').replace('rbf-original1337-first0035-cache-numeric-20261030-transport-repair-20261101','rbf-original1337-first0035-cache-numeric-20261031').replace('bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb','68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d').replace('bcfecfe07dddb1cdc0360d343bfa7de604f109980a2fad2c0c00740f828b0a54',sha(inventory)).replace('935f9e7fefb0bacdfaf317896cd4eb297daefb4927433f1a4d901343d51d2fff',sha(p['reader'])).replace("HERE = Path(__file__).absolute().parent.parent","HERE = Path(__file__).absolute().parent.parent").replace("HERE / 'collect0035_terminal_inventory_remote.py'","Path(__file__).absolute().parent / 'collect0035_terminal_inventory_remote.py'").replace("HERE / 'check0035_terminal_reports_remote.py'","Path(__file__).absolute().parent / 'read0035_terminal_reports_remote.py'").replace("archive = task.artifacts['replay-rank3']","archive = task.artifacts['replay-rank1']")
# All transport/validation functions compile remotely; none are executed against an absent job.
ns={'__name__':'preparation_only','__file__':'/tmp/P/series/sequence0035/controller.py'};exec(compile(controller,'controller.py','exec'),ns)
ni={'__name__':'inventory_preparation_only'};exec(compile(inventory,'inventory.py','exec'),ni)
assert str(ni['ROOT'])=='/home/lbin/rbf-original1337-first0035-cache-numeric-20261031'
assert ni['CONTRACT']=='68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d'
assert ni['MANIFEST']==g['stage_manifest_SHA'] and ni['READER']==sha(p['reader'])
# Host-side controller contains no hashing/AST/test/numeric implementation.
imports=[(n.module or '') for n in ast.walk(ast.parse(controller)) if isinstance(n,ast.ImportFrom)]
for n in ast.walk(ast.parse(controller)):
 if isinstance(n,ast.Import):imports += [a.name for a in n.names]
assert not any(x.split('.')[0] in ['hashlib','ast','numpy','torch'] for x in imports)
assert "replay-rank1" in controller and "replay-rank3" not in controller
assert 'original7_current_SHA_still_required=True' in controller
print(json.dumps({'inventory_source':inventory,'controller_source':controller,'proof':{'at':datetime.datetime.now().astimezone().isoformat(),'inventory_SHA256':sha(inventory),'controller_SHA256':sha(controller),'reader_SHA256':sha(p['reader']),'original_terminal_CID_start_image_restart_checks_retained':True,'Mac_transport_only_imports_checked':True,'original7_and_final_source_join_still_required':True,'real_collection_or_numeric_attempt':False,'candidate_compiled_on112':True}}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True,timeout=60)
with (H/'remote-transport-preparation-execution.json').open('x') as f:json.dump({'exit_code':r.returncode,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
x=json.loads(r.stdout)
for name,raw in [('collect0035_terminal_inventory_remote.py',x['inventory_source']),('collect0035_outputs_via112_once.py',x['controller_source']),('remote-terminal-transport-preparation.json',json.dumps(x['proof'],indent=2)+'\n')]:
 with (H/name).open('x') as f:f.write(raw)
print(json.dumps(x['proof']))
