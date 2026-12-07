"""New capacity-verifier software fixtures and corrupt-output rejection only."""
from pathlib import Path
import copy,hashlib,json,datetime
from decoder_capacity import verify_summary,sha
D=Path(__file__).parent
O=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-independent-action-capacity-undecided-software-v1-20261002')
assert not O.exists();O.mkdir()
support=((-1,),(-1,0),(-1,0,1));slots=[(0,0),(1,0),(0,1)]
prefixes={1:(0,1,-1),2:(1,2,-1),3:(2,3,-1),4:(1,2,0),5:(4,3,1)}
s=dict(nodes=3,output_handle=5,fallback_handle=5,active=[dict(handle=3,log_weight=0.)],decision_indices=[1,2],resource_limited=True,branches=[dict(handle=3),dict(handle=5)],decision=dict(decision_rule='conditional_Hamming_capacity_undecided',status='undecided',resource_limited=True,resource_limit_kind='full_action_materialization_nodes',required_nodes=3,available_nodes=2,fallback_handle=5,risk_bound=1.,numeric_certificate=False,conditional_risk=None,relaxed_bayes_lower=None,optimization_gap=None,action_search_complete=False,action_space='all_supported_legal_histories',empty_loss_scope=False,selected_outside_active=True,action_search_steps=0,action_materialization_steps=0,action_materialization_prefixes=0))
def check(x,sp=support,sl=slots,px=prefixes,cap=2):return verify_summary(x,sp,sl,px,17,32,.1,cap)
accepted=[];rejected=[]
for case in ('outside_active','inside_active','empty_scope'):
 v=copy.deepcopy(s)
 if case=='inside_active':v['active']=[dict(handle=5,log_weight=0.)];v['decision']['selected_outside_active']=False
 if case=='empty_scope':v['decision_indices']=[];v['decision']['empty_loss_scope']=True
 got=check(v);assert got['capacity_undecided'] and not got['complete'] and not got['conditional_optimality_claimed'];accepted.append(case)
mutations={
 'false_complete':lambda v:v['decision'].update(action_search_complete=True),
 'false_numeric_certificate':lambda v:v['decision'].update(numeric_certificate=True),
 'false_conditional_risk':lambda v:v['decision'].update(conditional_risk=0.),
 'false_lower_bound':lambda v:v['decision'].update(relaxed_bayes_lower=0.),
 'false_gap':lambda v:v['decision'].update(optimization_gap=0.),
 'nonconservative_risk':lambda v:v['decision'].update(risk_bound=.99),
 'wrong_required_nodes':lambda v:v['decision'].update(required_nodes=2),
 'wrong_declared_cap':lambda v:v['decision'].update(available_nodes=3),
 'wrong_fallback':lambda v:v.update(fallback_handle=3),
 'missing_own_state':lambda v:v.update(branches=[dict(handle=3)]),
 'not_undecided':lambda v:v['decision'].update(status='accepted'),
 'missing_component_limited':lambda v:v.update(resource_limited=False),
 'false_outside':lambda v:v['decision'].update(selected_outside_active=False),
 'charged_search':lambda v:v['decision'].update(action_search_steps=1),
 'materialized_action':lambda v:v['decision'].update(action_materialization_steps=3),
 'duplicate_loss_indices':lambda v:v.update(decision_indices=[1,1]),
 'nonfinite_weight':lambda v:v.update(active=[dict(handle=3,log_weight=float('nan'))]),
 'partial_fallback':lambda v:(v.update(output_handle=4,fallback_handle=4),v['decision'].update(fallback_handle=4)),
}
for case,mutate in mutations.items():
 v=copy.deepcopy(s);mutate(v)
 try:check(v)
 except AssertionError:rejected.append(case)
 else:raise AssertionError('corruption admitted: '+case)
for case,kw in [('same_frame_root_collision',dict(sl=[(0,0),(1,0),(0,0)])),('outside_parent_support',dict(sp=((-1,),(-1,),(-1,0,1)))),('not_actually_over_capacity',dict(cap=3))]:
 try:check(s,**kw)
 except AssertionError:rejected.append(case)
 else:raise AssertionError('corruption admitted: '+case)
# These are verifier software tests, not model output or experimental acceptance.
report=dict(kind='rbf_independent_action_capacity_undecided_verifier_software_gate_v1',checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources={p.name:sha(p) for p in D.glob('*.py')},accepted_software_cases=accepted,rejected_semantic_mutations=rejected,atol=1e-8,rtol=1e-8,production_imports=False,production_rerun=False,real_cohort_admitted=False,full_Stage2_complete=False,paper_performance_complete=False)
(O/'software-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'software_cases':len(accepted),'rejected_mutations':len(rejected),'real_cohort_admitted':False,'receipt':str(O/'software-gate.json')}))
