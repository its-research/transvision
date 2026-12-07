"""Actual unit-grid/source-binding validation with rejected evidence mutations."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent;s=importlib.util.spec_from_file_location('scope_audit',P/'audit_existing_scope.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
x=json.loads(m.UNIT.read_bytes());units=x['units'];a=json.loads(m.BINDING.read_bytes());case=a['exact_six_check_case_join']['cases'][0];raw=json.loads(Path(case['reports']['raw']['path']).read_bytes());factors=json.loads(Path(case['reports']['factors']['path']).read_bytes());unit=next(u for u in units if (u['seed'],u['sequence_id'],u['delay_us'])==(raw['seed'],raw['sequence_id'],raw['delay_us']))
m.grid_check(units);m.bind_case(unit,case,raw,factors);checks=['actual complete81grid source checked','actual first accepted raw/factor unit binding checked']
for name,mutate in [('missing unit',lambda u:u.pop()),('duplicate unit',lambda u:u.__setitem__(1,copy.deepcopy(u[0]))),('wrong seed',lambda u:u[0].update(seed=1)),('wrong delay',lambda u:u[0].update(delay_us=1)),('partial event count',lambda u:u[0].update(events=146)),('wrong factor total',lambda u:u[0].update(expected_original_factor_rows=12188))]:
 u=copy.deepcopy(units);mutate(u)
 try:m.grid_check(u)
 except AssertionError:checks.append(name+' rejected')
 else:raise AssertionError('bad fullgrid admitted '+name)
for name,mutate in [('wrong raw checkpoint',lambda r,f:r.update(checkpoint_sha256='0'*64)),('wrong source config hash',lambda r,f:r.update(frozen_configuration_sha256='0'*64)),('wrong schedule',lambda r,f:r.update(schedule_sha256='0'*64)),('wrong cache',lambda r,f:r.update(cache_manifest_sha256='0'*64)),('wrong DB binding',lambda r,f:r.update(database_sha256='0'*64)),('wrong factor raw source',lambda r,f:f.update(raw_report_sha256='0'*64)),('partial fullsequence claim',lambda r,f:r.update(complete_original_sequence=False)),('missing raw row',lambda r,f:r.update(rows=12188)),('loosened semantic tolerance',lambda r,f:r.update(rtol=1e-7)),('loosened factor tolerance',lambda r,f:f.update(atol=1e-3)),('promoted raw to whole tracker',lambda r,f:r.update(full_tracker_accepted=True)),('promoted factor to whole tracker',lambda r,f:f.update(full_tracker_accepted=True))]:
 r,f=copy.deepcopy((raw,factors));mutate(r,f)
 try:m.bind_case(unit,case,r,f)
 except AssertionError:checks.append(name+' rejected')
 else:raise AssertionError('bad scoped acceptance admitted '+name)
report=json.loads((P/'source-bound-full-method-scope-audit.json').read_bytes());assert report['scoped_numeric_qualified_units']==5 and report['verified_complete9sequence_cohorts']==0;assert report['not_a_learned_priority_full_method_result'] and not report['formal_G_accepted'] and not report['formal_H_accepted'] and not report['formal_I_accepted'] and not report['publication_ready'];checks.append('fiveboundunits never promoted to native metrics fullmethod or formal cost')
(P/'scope-source-rejection-controls.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,existing_scope_receipts_checked=True,new_numeric_or_metric_or_model_execution=False,new_scientific_acceptance=False,live_process_modified=False),indent=2)+'\n');print(json.dumps(dict(passed=len(checks),new_scientific_acceptance=False)))
