"""Read original syntax again; independently check rational results with Decimal90."""
from pathlib import Path
import ast,copy,datetime,hashlib,json
from decimal import Decimal,localcontext
HERE=Path(__file__).resolve().parent
EXPECTED_IDS={'finite_likelihood_ratio','common_action_space','model_calibration','conditional_component_independence'}
def ref(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def function(source,name):return next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
def value(fn,name):return next(x.value for x in fn.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in x.targets))
def literal(source,node):return Decimal(ast.get_source_segment(source,node))
def dec(x):
 assert set(x)=={'numerator','denominator'} and type(x['numerator']) is type(x['denominator']) is int and x['denominator']>0
 return Decimal(x['numerator'])/Decimal(x['denominator'])
def same(x,y):assert abs(dec(x)-y)<Decimal('1e-65')
def validate(r):
 assert r['kind']=='four_original_premise_fixture_independent_rational_arithmetic_v1' and r['case_count']==len(r['cases'])==4
 assert {c['id'] for c in r['cases']}==EXPECTED_IDS
 assert r['original_fixtures_not_modified'] and r['original_software_tests_not_rerun'] and r['independent_exact_arithmetic_only']
 for k in ['production_modules_imported','dataset_or_model_or_event_replay','source_publication_or_network','added_CPU_RAM_thread_affinity_or_GPU_limits','numerical_interval_certificate','real_data_calibration_or_recovery_gain_proven','full_F_accepted','full_A_K_complete']:assert r[k] is False
 for pin in r['source_pins']:assert ref(Path(pin['path']))==pin
 assert ref(Path(r['entry']['path']))==r['entry']
 source={Path(x['path']).name:Path(x['path']).read_text() for x in r['source_pins']};test=source['test_hypothesis_bank.py'];pipe=source['verify_recoverable_pipeline.py'];rows={c['id']:c for c in r['cases']}
 with localcontext() as ctx:
  ctx.prec=90
  f=function(test,'test_bayes_omitted_mass_formula_and_likelihood_ratio_bound');a,b=value(f,'amplified'),value(f,'false_bound');eta=literal(test,a.args[0]);true_ratio=literal(test,a.keywords[0].value.args[0]);claimed_ratio=literal(test,b.keywords[0].value.args[0]);c=rows['finite_likelihood_ratio'];i=c['inputs'];x=c['exact'];same(i['prior_omitted'],eta);same(i['true_likelihood_ratio'],true_ratio);same(i['unsupported_kappa'],claimed_ratio)
  retained=(1-eta)/true_ratio;omitted=eta;posterior=omitted/(retained+omitted);invalid=eta*claimed_ratio/(1-eta+eta*claimed_ratio);same(x['posterior_omitted'],posterior);same(x['valid_kappa_upper'],posterior);same(x['invalid_kappa_upper'],invalid);assert true_ratio>claimed_ratio and posterior>invalid
  f=function(test,'test_shared_action_space_and_calibration_are_necessary_not_automatically_true');lossnode=value(f,'losses').args[0];loss=[[literal(test,y) for y in row.elts] for row in lossnode.elts];assert ast.unparse(value(f,'restricted_regret'))=='losses[1, 0] - losses[0, 0]'
  c=rows['common_action_space'];i=c['inputs'];x=c['exact'];assert i['full_action_indices']==[0,1] and i['restricted_action_indices']==[1] and dec(i['omitted'])==0 and [dec(t) for t in i['posterior']]==[Decimal(1)]
  assert [[dec(y) for y in row] for row in i['loss_rows']]==loss;same(x['restricted_regret'],loss[1][0]-loss[0][0]);same(x['inapplicable_same_action_bound'],Decimal(0));assert dec(x['restricted_regret'])>0
  modelnode=value(f,'model').args[0];model=[literal(test,x) for x in modelnode.elts];assert ast.unparse(value(f,'truth'))=='model[::-1]';truth=list(reversed(model));c=rows['model_calibration'];i=c['inputs'];x=c['exact'];assert [dec(y) for y in i['model']]==model and [dec(y) for y in i['truth']]==truth
  assert [[dec(y) for y in row] for row in i['loss_rows']]==[[0,1],[1,0]];assert x['model_action']==0 and x['true_optimal_action']==1
  regret=truth[1]-truth[0];zeta=sum(abs(a-b) for a,b in zip(model,truth))/2;eta=Decimal('0.001');same(i['model_omitted'],eta);same(x['true_regret'],regret);same(x['model_truth_TV'],zeta);same(x['invalid_zero_model_error_bound'],eta);same(x['valid_TV_aware_but_trivial_bound'],min(Decimal(1),eta+2*zeta));assert regret>eta
  f=function(pipe,'independence_counterexample');node=value(f,'coupled_weights');w={ast.literal_eval(k):literal(pipe,v) for k,v in zip(node.keys,node.values)};c=rows['conditional_component_independence'];i=c['inputs'];x=c['exact'];assert {k:dec(v) for k,v in i['coupled_joint_weights'].items()}==w
  assert [dec(v) for v in i['independent_local_Z']]==[2,2] and [dec(v) for v in i['local_omitted']]==[Decimal('.5'),Decimal('.5')] and i['retained_joint_state']=='unmatched_unmatched'
  z=sum(w.values());kept=w['unmatched_unmatched'];product_eta=1-Decimal('.5')**2;same(x['true_joint_Z'],z);same(x['invalid_factorized_Z'],Decimal(4));same(x['true_joint_omitted'],1-kept/z);same(x['inapplicable_product_omitted'],product_eta);same(x['dependence_determinant'],w['unmatched_unmatched']*w['matched_matched']-w['unmatched_matched']*w['matched_unmatched']);assert dec(x['dependence_determinant'])!=0 and 1-kept/z>product_eta
  for c in rows.values():assert c['premise_holds'] is False and c['invalid_guarantee_rejected'] is True
 return dict(cases=4,all_original_source_literal_inputs_rebound=True,independent_decimal_precision=90,comparison_absolute_tolerance='1e-65',all_invalid_guarantees_rejected=True)
def main():
 path=HERE/'rational-source-bound-report.json';r=json.loads(path.read_text());accepted=validate(r);checks=['original four rational-source reports independently accepted']
 mutations=[('wrong_count',lambda x:x.update(case_count=3)),('wrong_case',lambda x:x['cases'][0].update(id='unknown')),('changed_source_SHA',lambda x:x['source_pins'][0].update(sha256='0'*64)),('changed_posterior',lambda x:x['cases'][0]['exact']['posterior_omitted'].update(numerator=0)),('unsupported_kappa',lambda x:x['cases'][0]['inputs']['unsupported_kappa'].update(numerator=1000000)),('deleted_full_action',lambda x:x['cases'][1]['inputs'].update(full_action_indices=[1])),('changed_calibration_regret',lambda x:x['cases'][2]['exact']['true_regret'].update(numerator=0)),('changed_joint_Z',lambda x:x['cases'][3]['exact']['true_joint_Z'].update(numerator=4)),('false_physical_claim',lambda x:x.update(real_data_calibration_or_recovery_gain_proven=True)),('false_full_F',lambda x:x.update(full_F_accepted=True))]
 for name,mutate in mutations:
  x=copy.deepcopy(r);mutate(x)
  try:validate(x)
  except (AssertionError,KeyError,ValueError):checks.append(name+' rejected')
  else:raise AssertionError('invalid report accepted: '+name)
 out=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='four_original_premise_fixture_independent_decimal_readback_v1',report=ref(path),entry=ref(Path(__file__)),accepted=accepted,controls=checks,controls_passed=len(checks),original_numerical_tolerances_not_relaxed=True,new_fixture_or_original_algorithm_runs=0,new_teacher_qualified_sequences=0,full_F_accepted=False,full_A_K_complete=False)
 with (HERE/'independent-readback.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(dict(readback=str(HERE/'independent-readback.json'),accepted=accepted,controls_passed=len(checks),full_F_accepted=False)))
if __name__=='__main__':main()
