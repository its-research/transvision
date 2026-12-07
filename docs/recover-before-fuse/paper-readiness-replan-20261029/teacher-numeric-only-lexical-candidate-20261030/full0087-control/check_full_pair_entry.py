from pathlib import Path
import ast,datetime,hashlib,json,importlib.util,types
p=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');old=p/'teacher-jumps-lexical-cache-candidate-20261030/full0087-control';root=p/'teacher-numeric-only-lexical-candidate-20261030';out=root/'full0087-control'
def load(name,q):
 s=importlib.util.spec_from_file_location(name,q);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def ref(q):
 raw=q.read_bytes();return dict(path=str(q),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def fns(q):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(q.read_bytes()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
a,b=fns(old/'compare_once.py'),fns(out/'compare_once.py');changed=[n for n in a if a[n]!=b[n]];assert set(changed)=={'observed_functions','run_arm','prepare','collect'}
compare=load('numeric_only_full_pair_review',out/'compare_once.py');numeric=load('frozen_numeric_review',compare.SOURCE/'oracle.py');jumps=load('original_jumps_review',compare.JUMPS)
t=numeric.tree_module;original=numeric.RootTree;seq='synthetic-pair-phase';r=t.digest(['persistent-forest-root',seq]);rows=[(0,None,0,None,None,None,'[]',r),(1,0,1,-1,0,None,'[0]',t.digest([r,0,-1,0]))]
def build():return numeric.RootTree(rows,[('s',0)],[[(-1,0.5)]],seq)
reference=build().weights;results=[]
for arm in ['baseline','candidate']:
 for phase in ['numeric','trajectory']:
  class Reader:
   class _ReadOnly:
    def _legacy_payload(self,*args):return None
  counts=compare.Counters()
  with compare.observed_functions(numeric,Reader,arm,jumps,counts,phase) as d:assert build().weights==reference
  assert numeric.RootTree is t.IndependentRootTree is original
  assert d['lexical_cache_enabled'] is (arm=='candidate' and phase=='numeric')
  stats=d['lexical_cache_stats']
  if stats:assert stats['misses']==(2 if phase=='numeric' else 0)
  results.append(dict(arm=arm,phase=phase,cache_enabled=d['lexical_cache_enabled'],cache_stats=stats,exact_weights=True,restored=True))
assert not (out/'once-output').exists() and not (out/'direct-human-full0087-numeric-only-cache-once.json').exists()
record=dict(at=datetime.datetime.now().astimezone().isoformat(),scope='full0087 numeric-only lexical paired control; preparation only',sources=[ref(out/n) for n in ['compare_once.py','independent_readback.py','run_approved_pair_with_receipt.py','summary_contract.py']],unchanged_functions=[n for n in a if a[n]==b[n]],changed_functions=changed,synthetic_routing_results=results,prior_full_pair=ref(old/'completed-control-assessment.json'),phase_installer_controls=ref(root/'synthetic-scoped-selection-controls.json'),events=20,labels_per_phase=17307,semantic_ATOL_RTOL=[1e-8,1e-8],new_authorization_required=True,old_approval_not_reused=True,output_absent=True,real_sequence_executed=False,Linux_qualified=False,remote_tasks_changed=False,formal_resource_benchmark=False)
with (out/'preparation.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
