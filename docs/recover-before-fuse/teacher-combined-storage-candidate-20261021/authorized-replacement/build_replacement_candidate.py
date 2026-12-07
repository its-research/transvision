"""Build a new producer candidate; no ClearML calls or numerical execution."""
import ast,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
D=P.parent.parent
O=D/'teacher-authorized-restart-20261011/four-A100-compact-20261020'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 original=O/'teacher3407-four-A100-compact-candidate.py'
 assert sha(original)=='da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b'
 old=original.read_text();helper=(P/'paired_gate.py').read_text()
 assert old.count('\ndef main():\n')==1
 new=old.replace('\ndef main():\n','\n'+helper+'\ndef main():\n')
 anchor="  plan=dict(plan,storage_task_id=task.id)\n  torch.multiprocessing.spawn"
 assert new.count(anchor)==1
 new=new.replace(anchor,"  plan=dict(plan,storage_task_id=task.id)\n  admit_and_install_combined_storage(task,base,plan)\n  torch.multiprocessing.spawn")
 ast.parse(new)
 out=P/'teacher3407_combined_storage_candidate.py';out.write_text(new)
 before=ast.parse(old);after=ast.parse(new)
 def functions(tree):return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
 a,b=functions(before),functions(after)
 assert set(b)-set(a)=={'admit_and_install_combined_storage'}
 assert all(a[k]==b[k] for k in a if k!='main')
 # Existing main changes only by the single new fail-closed gate call.
 main_after=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name=='main')
 class Strip(ast.NodeTransformer):
  def visit_Expr(self,node):
   if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='admit_and_install_combined_storage':return None
   return self.generic_visit(node)
 assert ast.dump(Strip().visit(main_after),include_attributes=False)==a['main']
 bundle=json.loads((P/'prefix-bundle-readiness.json').read_text())
 binding=json.loads((P.parent/'full-runtime-source-binding.json').read_text())
 actual=json.loads((P/'live-original-plan-bound.json').read_text())
 assert actual['original_task']=='2642a57055da45d19d817b131d84fac1' and actual['source_sha256']==sha(original)
 plan=actual['original_plan']
 assert plan['bootstrap_sha256']==sha(original)
 assert len(plan['admitted_GPU_UUIDs'])==4 and plan['compact_storage_software_controls_passed'] is True
 plan['bootstrap_sha256']=sha(out)
 plan['combined_storage_gate']=dict(sequence='0000',events=8,target_atol=1e-8,target_rtol=1e-8,full_teacher_acceptance=False,bundle_sha256=bundle['bundle']['sha256'],bundle_bytes=bundle['bundle']['bytes'],members=bundle['members'],source_binding_sha256=sha(P.parent/'full-runtime-source-binding.json'),changed_sources={r['path']:{'before_sha256':r['original_sha256'],'sha256':r['candidate_sha256']} for r in binding['files'] if r['original_sha256']!=r['candidate_sha256']},original_runtime_bootstrap_sha256=sha(original))
 (P/'replacement-plan-candidate.json').write_text(json.dumps(plan,indent=2)+'\n')
 record=dict(original_bootstrap_sha256=sha(original),candidate_bootstrap_sha256=sha(out),helper_sha256=sha(P/'paired_gate.py'),candidate_plan_sha256=sha(P/'replacement-plan-candidate.json'),unchanged_producer_functions=sorted(k for k in a if k!='main'),original_main_unchanged_except_gate_call=True,configuration_model_inputs_budgets_tolerances_unchanged=True,production_start_requires_pair_and_independent_target_pass=True,requires_preservation_retry_approval=True,old_teacher_stopped=False,remote_submitted=False,full46_teacher_accepted=False)
 (P/'replacement-candidate-readiness.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps(record))
if __name__=='__main__':main()
