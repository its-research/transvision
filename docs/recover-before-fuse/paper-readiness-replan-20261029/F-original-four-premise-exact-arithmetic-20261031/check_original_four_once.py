"""First independent exact arithmetic on four existing source fixtures; no model replay."""
from pathlib import Path
import ast,datetime,hashlib,json,time,os
from fractions import Fraction as Q
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
TEST=ROOT/'tests/event_track_v2x/test_hypothesis_bank.py'
PIPE=ROOT/'tools/event_track_v2x/verify_recoverable_pipeline.py'
THEORY=Path('/Users/lbin/thesis/tracking/recover-before-fuse/theory.md')
def ref(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def nodes(p,name):return next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
def assigned(fn,name):return next(x.value for x in fn.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in x.targets))
def q(x):return Q(str(x))
def vec(x):return [q(v) for v in x]
def rat(x):return dict(numerator=x.numerator,denominator=x.denominator)
def risk(prob,loss):return sum((p*l for p,l in zip(prob,loss)),Q(0))
def main():
 assert not (HERE/'attempt-once-claim.json').exists()
 before=[ref(TEST),ref(PIPE),ref(THEORY)]
 authority=ROOT/'docs/recover-before-fuse/paper-readiness-replan-20261029/operating-plan-current.json'
 assert set(json.loads(authority.read_text())['scope_packages'])==set('ABCDEFGHIJK')
 began=time.monotonic();cpu=time.process_time()
 with (HERE/'attempt-once-claim.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry=ref(Path(__file__)),source_pins=before,scope='Original full-goal F premise counterexample independent arithmetic; existing literal fixtures only',automatic_retry=False,model_dataset_or_event_replay=False),f,indent=2)
 cases=[]
 # Extract original constants from syntax; do not execute or import the tested implementation.
 f=nodes(TEST,'test_bayes_omitted_mass_formula_and_likelihood_ratio_bound')
 a,b=assigned(f,'amplified'),assigned(f,'false_bound')
 assert a.func.id==b.func.id=='posterior_omitted_mass'
 eta=q(ast.literal_eval(a.args[0]));r=q(ast.literal_eval(a.keywords[0].value.args[0]));k=q(ast.literal_eval(b.keywords[0].value.args[0]));assert eta==q(ast.literal_eval(b.args[0]))
 assert (eta,r,k)==(Q(1,1000),Q(1000000),Q(2))
 prior=[1-eta,eta];likelihood=[1/r,Q(1)];weights=[x*y for x,y in zip(prior,likelihood)];post=weights[1]/sum(weights);formula=eta*r/(1-eta+eta*r);invalid=eta*k/(1-eta+eta*k)
 assert post==formula and post>invalid and r>k
 cases.append(dict(id='finite_likelihood_ratio',source_function=f.name,inputs=dict(prior_omitted=rat(eta),true_likelihood_ratio=rat(r),unsupported_kappa=rat(k)),exact=dict(posterior_omitted=rat(post),valid_kappa_upper=rat(formula),invalid_kappa_upper=rat(invalid)),premise='v/u <= claimed finite kappa',premise_holds=False,invalid_guarantee_rejected=True,valid_model_statement='Actual kappa gives equality; unsupported smaller kappa is rejected'))
 f=nodes(TEST,'test_shared_action_space_and_calibration_are_necessary_not_automatically_true')
 arr=assigned(f,'losses');losses=[[q(x) for x in row] for row in ast.literal_eval(arr.args[0])];assert losses==[[Q(0)],[Q(1)]]
 p=[Q(1)];full=[risk(p,row) for row in losses];regret=full[1]-min(full);assert regret==1
 cases.append(dict(id='common_action_space',source_function=f.name,inputs=dict(posterior=[rat(x) for x in p],loss_rows=[[rat(x) for x in row] for row in losses],full_action_indices=[0,1],restricted_action_indices=[1],omitted=rat(Q(0))),exact=dict(restricted_regret=rat(regret),inapplicable_same_action_bound=rat(Q(0))),premise='Both decisions minimize over the same action space',premise_holds=False,invalid_guarantee_rejected=True,valid_model_statement='Zero omitted probability does not restore a deleted action'))
 model=vec(ast.literal_eval(assigned(f,'model').args[0]));assert model==[Q(999,1000),Q(1,1000)];truth=model[::-1];loss=[[Q(0),Q(1)],[Q(1),Q(0)]];modelrisk=[risk(model,row) for row in loss];truerisk=[risk(truth,row) for row in loss];action=min(range(2),key=lambda a:modelrisk[a]);trutha=min(range(2),key=lambda a:truerisk[a]);regret=truerisk[action]-truerisk[trutha];zeta=sum(abs(a-b) for a,b in zip(model,truth))/2;eta=Q(1,1000);corrected=min(Q(1),eta+2*zeta);assert regret==Q(499,500) and regret>eta and regret<=corrected
 cases.append(dict(id='model_calibration',source_function=f.name,inputs=dict(model=[rat(x) for x in model],truth=[rat(x) for x in truth],loss_rows=[[rat(x) for x in row] for row in loss],model_omitted=rat(eta)),exact=dict(model_action=action,true_optimal_action=trutha,true_regret=rat(regret),model_truth_TV=rat(zeta),invalid_zero_model_error_bound=rat(eta),valid_TV_aware_but_trivial_bound=rat(corrected)),premise='Model posterior cannot be assumed equal to truth',premise_holds=False,invalid_guarantee_rejected=True,valid_model_statement='Known synthetic TV term restores only the trivial unit bound; real-data TV remains unknown'))
 f=nodes(PIPE,'independence_counterexample');raw=ast.literal_eval(assigned(f,'coupled_weights'));weights={k:q(v) for k,v in raw.items()};assert weights==dict(unmatched_unmatched=Q(1),unmatched_matched=Q(1),matched_unmatched=Q(1),matched_matched=Q(100))
 z=sum(weights.values());omitted=(z-weights['unmatched_unmatched'])/z;local_Z=[Q(2),Q(2)];invalid_z=local_Z[0]*local_Z[1];eta1=eta2=Q(1,2);product_omitted=1-(1-eta1)*(1-eta2);det=weights['unmatched_unmatched']*weights['matched_matched']-weights['unmatched_matched']*weights['matched_unmatched'];assert z==103 and invalid_z==4 and det!=0 and omitted>product_omitted
 cases.append(dict(id='conditional_component_independence',source_function=f.name,inputs=dict(coupled_joint_weights={k:rat(v) for k,v in weights.items()},independent_local_Z=[rat(x) for x in local_Z],local_omitted=[rat(eta1),rat(eta2)],retained_joint_state='unmatched_unmatched'),exact=dict(true_joint_Z=rat(z),invalid_factorized_Z=rat(invalid_z),dependence_determinant=rat(det),true_joint_omitted=rat(omitted),inapplicable_product_omitted=rat(product_omitted)),premise='All coupling factors recorded and conditional factorization valid',premise_holds=False,invalid_guarantee_rejected=True,valid_model_statement='Uncoupled all-one model has Z4 and omitted3/4; these do not certify the coupled model'))
 assert [ref(TEST),ref(PIPE),ref(THEORY)]==before
 out=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='four_original_premise_fixture_independent_rational_arithmetic_v1',source_pins=before,entry=ref(Path(__file__)),case_count=4,cases=cases,original_fixtures_not_modified=True,original_software_tests_not_rerun=True,production_modules_imported=False,dataset_or_model_or_event_replay=False,source_publication_or_network=False,added_CPU_RAM_thread_affinity_or_GPU_limits=False,independent_exact_arithmetic_only=True,numerical_interval_certificate=False,real_data_calibration_or_recovery_gain_proven=False,new_teacher_qualified_sequences=0,full_F_accepted=False,full_A_K_complete=False,wall_seconds=time.monotonic()-began,CPU_seconds=time.process_time()-cpu)
 with (HERE/'rational-source-bound-report.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(dict(report=str(HERE/'rational-source-bound-report.json'),case_count=4,wall_seconds=out['wall_seconds'],full_F_accepted=False)))
if __name__=='__main__':main()
