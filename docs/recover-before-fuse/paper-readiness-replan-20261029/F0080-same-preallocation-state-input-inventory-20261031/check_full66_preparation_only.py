"""Full source/AST/authority preparation checks; never import numerical oracles."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent

def ref(p):p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def checked(pin):assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def main():
 spec=importlib.util.spec_from_file_location('held_baseline_entry_no_numeric_import',P/'run_full66_baseline_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 a=dict(approved=True,direct_human_reply_received=True,scope='F0080_complete66_preallocation_independent_baseline_once',entry_SHA=ref(P/'run_full66_baseline_once.py')['sha256'],input_manifest_SHA=m.INPUT_SHA,oracle_pins_SHA=m.PINS_SHA,execution_count=1,sequence='0080',seed=1337,event_ordinal=10,allocation_steps=66,candidate_labels=396,components=7,semantic_ATOL_RTOL=[1e-8,1e-8],factor_tolerance_inherited_only=[1e-4,1e-4],independent_search_and_action_baseline_only=True,no_counterfactual_GT_or_model_execution=True,preserve_current_processes_and_sources=True,no_new_CPU_RAM_thread_affinity_GPU_limits=True,automatic_retry=False)
 checks=[];m.validate_authority(a,a['entry_SHA']);checks.append('synthetic exact once baseline authority accepted without execution')
 for k,v in [('approved',False),('direct_human_reply_received',False),('scope','counterfactual'),('entry_SHA','0'*64),('input_manifest_SHA','0'*64),('oracle_pins_SHA','0'*64),('execution_count',2),('sequence','0002'),('seed',3407),('event_ordinal',11),('allocation_steps',4),('candidate_labels',1),('components',1),('semantic_ATOL_RTOL',[1e-7,1e-7]),('factor_tolerance_inherited_only',[1e-3,1e-3]),('independent_search_and_action_baseline_only',False),('no_counterfactual_GT_or_model_execution',False),('preserve_current_processes_and_sources',False),('no_new_CPU_RAM_thread_affinity_GPU_limits',False),('automatic_retry',True)]:
  b=copy.deepcopy(a);b[k]=v
  try:m.validate_authority(b,a['entry_SHA'])
  except AssertionError:checks.append(k+' mismatch rejected')
  else:raise AssertionError(k)
 manifest=checked(ref(P/'complete66-source-input-manifest.json'));assert ref(P/'complete66-source-input-manifest.json')['sha256']==m.INPUT_SHA
 pins=checked(ref(P/'baseline-original-oracle-pins.json'));assert ref(P/'baseline-original-oracle-pins.json')['sha256']==m.PINS_SHA
 for pin in pins.values():assert ref(pin['path'])==pin
 snapshots={k:checked(pin) for k,pin in manifest['snapshot_objects'].items()};assert len(snapshots)==79 and all(ref(manifest['snapshot_objects'][k]['path'])['sha256']==k for k in snapshots)
 checks.append('all79 input snapshot and5 original oracle source SHA checks passed')
 context=checked(manifest['same_preallocation_context']);audit=checked(manifest['original_full66_audit']);live=sorted(int(k) for k in context['initial_search_witnesses']['components']);assert len(live)==7
 states={c:copy.deepcopy(snapshots[context['initial_search_witnesses']['components'][str(c)]]) for c in live};prefixes={int(k):checked(pin) for k,pin in manifest['final_committed_prefixes'].items()}
 total=context['first_allocation_context']['global_prefix_count'];frontier=context['first_allocation_context']['global_frontier_count'];remaining=256;labels=0
 for selection in audit['allocation_trace']:
  c=selection['allocation_training']['causal_search_context'];assert c['global_prefix_count']==total and c['global_frontier_count']==frontier and c['remaining']==remaining
  for r in selection['allocation_training']['candidates']:
   cid=r['component'];before=snapshots[r['probe_witness']['before_sha256']];assert before==states[cid];labels+=1
  chosen=selection['component'];r=next(v for v in selection['allocation_training']['candidates'] if v['component']==chosen);after=snapshots[r['probe_witness']['after_sha256']];assert after['prefixes']==prefixes[chosen][:after['prefix_count']]
  total+=after['prefix_count']-states[chosen]['prefix_count'];frontier+=len(after['frontier'])-len(states[chosen]['frontier']);states[chosen]=after;remaining-=selection['charged_search_steps']
 assert labels==396 and remaining==0 and frontier==audit['total_frontier']
 assert all(sorted(v['handle'] for v in summary['active'])==states[summary['component']]['active'] for summary in audit['components']);checks.append('all66 recorded source contexts396 labels selected prefix continuities and final active memberships source-consistent without numerical replay')
 source=Path(pins['trajectory']['path']).read_text();t=ast.parse(source);loop=next(n for n in ast.walk(t) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='selection' and ast.unparse(n.iter)=="audit['allocation_trace']")
 parents={c:n for n in ast.walk(t) for c in ast.iter_child_nodes(n)};siblings=parents[loop].body;i=siblings.index(loop);end=next(j for j in range(i+1,len(siblings)) if isinstance(siblings[j],ast.Assign) and any(isinstance(n,ast.Tuple) and any(isinstance(x,ast.Name) and x.id=='old_n' for x in n.elts) for n in siblings[j].targets))
 new=ast.parse((P/'run_full66_baseline_once.py').read_text());fn=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='numerical_baseline');j=next(k for k,n in enumerate(fn.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='selection')
 assert [ast.dump(n,include_attributes=False) for n in siblings[i:end]]==[ast.dump(n,include_attributes=False) for n in fn.body[j:j+end-i]];checks.append('complete original66step numerical loop and final event assertions AST unchanged')
 assert not (P/'baseline-once').exists();checks.append('real baseline never executed and no numerical reference imported by preparation')
 assert not any(k.startswith('pinned_original_baseline') for k in __import__('sys').modules)
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,entry=ref(P/'run_full66_baseline_once.py'),collector=ref(P/'collect_full66_baseline_once.py'),input_manifest=ref(P/'complete66-source-input-manifest.json'),oracle_pins=ref(P/'baseline-original-oracle-pins.json'),new_numeric_or_model_or_counterfactual_execution=False)
 with (P/'baseline-preparation-controls.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(passed=len(checks),numeric_executed=False,entry=result['entry'])))
if __name__=='__main__':main()
