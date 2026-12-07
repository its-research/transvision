"""Synthetic routing and restoration checks; no real sequence/model execution."""
from pathlib import Path
import importlib.util,hashlib,json,datetime,copy
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'teacher3407-3090-optimized-restart-20261029/software-control-results/runtime/independent-storage-v2/oracle.py'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
numeric=load('frozen_numeric_phase_selection_control',SOURCE)
helper=load('candidate_phase_selection',HERE/'numeric_only_scope.py')
tree=numeric.tree_module; original=numeric.RootTree; verify=numeric.verify_candidate
seq='synthetic-phase-selection';root=tree.digest(['persistent-forest-root',seq])
prefix=[(0,None,0,None,None,None,'[]',root),(1,0,1,-1,0,None,'[0]',tree.digest([root,0,-1,0]))]
def build(cls, rows=prefix):return cls(rows,[('source',0)],[[(-1,0.5)]],seq)
def fields(obj):return {k:copy.deepcopy(getattr(obj,k)) for k in ['weights','allowed','enter','exit','row_lse']}
baseline=fields(build(original));progress=[]
with helper.installed(numeric,progress.append) as record:
 record['current_phase']='numeric';assert fields(build(numeric.RootTree))==baseline
 before=record['counts'].copy()
 record['current_phase']='trajectory';assert fields(build(numeric.RootTree))==baseline
 # Repeated trajectory checks must not even enter the lexical decoder.
 for _ in range(3):assert fields(build(numeric.RootTree))==baseline
 invalid=list(prefix);invalid[1]=(*prefix[1][:6],'[]',prefix[1][7])
 try:build(numeric.RootTree,invalid)
 except AssertionError:pass
 else:raise AssertionError('Broken jumps accepted')
 record['current_phase']='unsupported'
 try:build(numeric.RootTree)
 except AssertionError:pass
 else:raise AssertionError('Unknown phase accepted')
 record['current_phase']='trajectory'
assert numeric.RootTree is tree.IndependentRootTree is original and numeric.verify_candidate is verify
assert record['lexical_cache_stats']['misses']==2 and record['lexical_cache_stats']['hits']==0
assert record['counts']['tree_verifications_completed']==5
try:
 with helper.installed(numeric,lambda x:None) as r:
  r['current_phase']='numeric';build(numeric.RootTree);raise RuntimeError('controlled exit')
except RuntimeError:pass
assert numeric.RootTree is tree.IndependentRootTree is original and numeric.verify_candidate is verify
numeric.ATOL=1e-7
try:
 with helper.installed(numeric,lambda x:None):raise RuntimeError('Incorrectly admitted')
except AssertionError:pass
finally:numeric.ATOL=1e-8
assert numeric.RootTree is original
for proof in [record['transformation'],record['trajectory_transformation']]:
 assert proof['reverse_transform_full_AST_equals_original'] and proof['original_assert_count']==proof['candidate_assert_count']==12
result=dict(at=datetime.datetime.now().astimezone().isoformat(),frozen_oracle_loaded=True,synthetic_only=True,exact_tree_fields_both_phases=True,trajectory_lexical_decoder_bypassed=True,malformed_jumps_rejected=True,unknown_phase_rejected=True,normal_and_exception_bindings_restored=True,altered_tolerance_rejected=True,both_phase_reverse_AST_and12_assertions_retained=True,lexical_stats=record['lexical_cache_stats'],real_sequence_parity=False,Linux_qualified=False,performance_proven=False,remote_task_changes=0,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
with (HERE/'synthetic-scoped-selection-controls.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result))
