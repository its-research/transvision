"""Derive a collector retaining all original postconditions and adding child checks."""
from pathlib import Path
import hashlib
P=Path(__file__).resolve().parent;O=P.parent/'first0030-complete-numeric-preparation';old=O/'collect_first0030_once.py';s=old.read_text()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
replace('/home/lbin/rbf-original1337-first0030-cache-numeric-20261028','/home/lbin/rbf-original1337-0030-trajectory-isolation-20261028')
replace("assert cp.read_bytes()==(HERE/cp.name).read_bytes();c=json.loads(cp.read_bytes())","assert cp.read_bytes()==(HERE/'candidate-contract.json').read_bytes();c=json.loads(cp.read_bytes())")
replace("manifest=json.loads((HERE/'source-stage-manifest.json').read_bytes())","manifest=json.loads((HERE/'candidate-source-stage-manifest.json').read_bytes())")
replace("assert sha(root/'source-stage-manifest.json')==sha(HERE/'source-stage-manifest.json')","assert sha(root/'source-stage-manifest.json')==sha(HERE/'candidate-source-stage-manifest.json')")
needle=" assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']\n"
extra=""" assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
 child=json.loads((v/'trajectory-child-result.json').read_bytes())
 assert child['kind']=='original_complete_trajectory_isolated_v1' and child['status']=='completed'
 assert child['database_sha256']==report['compact_database_sha256'] and child['contract_sha256']==sha(cp)
 assert child['source_manifest_sha256']==c['metadata']['sources']['sha256']
 assert child['worker_sha256']==c['trajectory_isolation']['worker_sha256'] and child['transport_open_count']>=1
 assert child['original_trajectory_invocations']==1 and child['numerical_tolerances']==[1e-8,1e-8]
 assert child['oracle_result']==report['numeric']['targets']
"""
replace(needle,extra)
replace("original_six_numeric_oracles_passed=True,original_factor_report=factor['factor_report'],","original_six_numeric_oracles_passed=True,isolated_full_trajectory_child_verified=True,\n  trajectory_child_report_SHA=sha(v/'trajectory-child-result.json'),original_factor_report=factor['factor_report'],")
compile(s,'collect_isolated_0030_once.py','exec')
with (P/'collect_isolated_0030_once.py').open('x') as f:f.write(s)
print('collector_sha256',sha(P/'collect_isolated_0030_once.py'))
