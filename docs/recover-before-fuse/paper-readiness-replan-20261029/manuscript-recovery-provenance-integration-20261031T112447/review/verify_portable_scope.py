from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
def check(p,pin):
 b=p.read_bytes();assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256'],str(p)
m=json.loads((R/'MANIFEST.json').read_bytes())
actual={p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
assert actual==set(m['files'])
for name,pin in m['files'].items():check(R/name,pin)
e=R/'evidence';a=json.loads((e/'source-bound-full-method-scope-audit.json').read_bytes())
for key,name in [('unit_plan','V2V81-unit-axis-manifest.json'),('native_input_binding','V2V-five-native-input-binding.json'),('qualified_six_scope_index','V2V-five-original-scope-index.json'),('formal_contract','formal-experiment-contract.md')]:check(e/name,a[key])
rows=json.loads((e/'qualified-scope-report-portable-map.json').read_bytes())['reports'];assert len(rows)==30
assert {r['original_path']:r['sha256'] for r in rows}=={r['path']:r['sha256'] for r in a['all30_scope_reports_currently_rehashed']}
for row in rows:check(R/row['portable_path'],row)
u=json.loads((e/'V2V81-unit-axis-manifest.json').read_bytes())['units'];keys={(x['seed'],x['delay_us'],x['sequence_id']) for x in u}
assert len(keys)==len(u)==a['planned_units']==81
accepted={(x['seed'],x['delay_us'],x['sequence_id']) for x in a['qualified_scope_rows']}
assert len(accepted)==a['scoped_numeric_qualified_units']==5
assert all(x['actual_allocation']=='bound' and not x['learned_priority_method_accepted'] and not x['native_metric_accepted'] for x in a['qualified_scope_rows'])
assert sum(sum(s==c['seed'] and d==c['delay_us'] for s,d,q in accepted)==9 for c in a['seed_delay_cohorts'])==a['verified_complete9sequence_cohorts']==0
assert not any(a[k] for k in ['formal_G_accepted','formal_H_accepted','formal_I_accepted','publication_ready','new_scientific_acceptance'])
print(json.dumps(dict(all_manifest_files_SHA_verified=True,scope_reports_SHA_verified=30,qualified_bound_units=5,planned_units=81,complete9sequence_cohorts=0,full_A_K_accepted=False)))
