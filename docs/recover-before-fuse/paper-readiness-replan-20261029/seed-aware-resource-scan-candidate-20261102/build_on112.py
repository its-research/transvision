from pathlib import Path
import ast,hashlib,json,sys,base64
p=json.load(sys.stdin);original=base64.b64decode(p['original'],validate=True)
assert hashlib.sha256(original).hexdigest()=='9298db0dc73d6e91c8b2386329b6b6465e059d58ef194e80d2fb5b8ef6b6fe68'
root=Path('/home/lbin/rbf-seed-aware-resource-scan-candidate-20261102');root.mkdir(exist_ok=False)
(root/'original.py').write_bytes(original);s=original.decode();changes=[]
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b);changes.append(a.splitlines()[0])
helper='''def inputs_for_seed(plan, seed):
    """One input tuple per declared seed, shared by all methods for that seed."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('declared integer seed required')
    roles = ('cache_manifest', 'schedule', 'gt_manifest')
    if 'seed_inputs' not in plan:
        return {key: plan[key] for key in roles}
    if any(key in plan for key in roles):
        raise ValueError('ambiguous common and per-seed inputs')
    rows = plan['seed_inputs']
    if type(rows) is not dict or set(rows) != {str(s) for s in SEEDS}:
        raise ValueError('exact three per-seed input tuples required')
    for row in rows.values():
        if type(row) is not dict or set(row) != set(roles):
            raise ValueError('complete per-seed cache/schedule/GT bindings required')
        for binding in row.values():
            if type(binding) is not dict or set(binding) != {'path', 'sha256'}:
                raise ValueError('explicit path and sha256 per seed input required')
    return rows[str(seed)]


def plan_kind(plan):
    if 'seed_inputs' in plan:
        return 'rbf_resource_scan_plan_v3_seed_inputs_GPU' if 'GPU_runtime' in plan else 'rbf_resource_scan_plan_v3_seed_inputs'
    return 'rbf_resource_scan_plan_v2_GPU' if 'GPU_runtime' in plan else 'rbf_resource_scan_plan_v1'


'''
a="def bindings(plan):\n    return [plan[k] for k in ('cache_manifest', 'schedule', 'gt_manifest', 'environment_lock')] + ([plan['GPU_runtime']] if 'GPU_runtime' in plan else [])"
b=helper+"def bindings(plan):\n    inputs = [value for seed in (SEEDS if 'seed_inputs' in plan else (SEEDS[0],)) for value in inputs_for_seed(plan, seed).values()]\n    return inputs + [plan['environment_lock']] + ([plan['GPU_runtime']] if 'GPU_runtime' in plan else [])"
replace(a,b)
replace("expected = 'rbf_resource_scan_plan_v2_GPU' if 'GPU_runtime' in plan else 'rbf_resource_scan_plan_v1'","expected = plan_kind(plan)")
a="""    cache = json.loads(checked(spec['cache_manifest']).read_bytes())
    gt = json.loads(checked(spec['gt_manifest']).read_bytes())
    if cache['split'] != 'train' or gt['protocol'] != spec['protocol'] or gt['fixture'] != spec['fixture']:
        raise ValueError('cache/GT selection split or fixture differs')
    if cache.get('fixture', False) and not spec['fixture']:
        raise ValueError('fixture cache cannot support a real scan')"""
b="""    for seed in (SEEDS if 'seed_inputs' in spec else (SEEDS[0],)):
        selected_inputs = inputs_for_seed(spec, seed)
        cache = json.loads(checked(selected_inputs['cache_manifest']).read_bytes())
        gt = json.loads(checked(selected_inputs['gt_manifest']).read_bytes())
        if cache['split'] != 'train' or gt['protocol'] != spec['protocol'] or gt['fixture'] != spec['fixture']:
            raise ValueError('cache/GT selection split or fixture differs')
        if cache.get('fixture', False) and not spec['fixture']:
            raise ValueError('fixture cache cannot support a real scan')"""
replace(a,b)
replace("result = {k: copy.deepcopy(spec[k]) for k in ('protocol', 'fixture', 'seeds', 'objective', 'constraints', 'cache_manifest', 'schedule', 'gt_manifest', 'environment_lock')}","result = {k: copy.deepcopy(spec[k]) for k in ('protocol', 'fixture', 'seeds', 'objective', 'constraints', 'environment_lock')}\n    if 'seed_inputs' in spec:\n        result['seed_inputs'] = copy.deepcopy(spec['seed_inputs'])\n    else:\n        result.update(copy.deepcopy(inputs_for_seed(spec, SEEDS[0])))")
replace("kind='rbf_resource_scan_plan_v1', jobs=jobs", "kind=plan_kind(spec), jobs=jobs")
replace("result.update(kind='rbf_resource_scan_plan_v2_GPU', GPU_runtime=copy.deepcopy(spec['GPU_runtime']),", "result.update(kind=plan_kind(spec), GPU_runtime=copy.deepcopy(spec['GPU_runtime']),")
replace("for job in plan['jobs']:\n            root = fresh_directory", "for job in plan['jobs']:\n            selected_inputs = inputs_for_seed(plan, job['seed'])\n            root = fresh_directory")
# Only the run_scan function changes its input lookups; freeze receives its own explicit routing below.
tree=ast.parse(s);n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_scan');lines=s.splitlines(keepends=True);a=''.join(lines[n.lineno-1:n.end_lineno]);b=a
for key in ['cache_manifest','schedule','gt_manifest']:b=b.replace("plan['"+key+"']","selected_inputs['"+key+"']")
b=b.replace("            progress.update(len(completed), force=True)","            if 'seed_inputs' in plan:\n                completed[-1]['seed_inputs'] = copy.deepcopy(selected_inputs)\n            progress.update(len(completed), force=True)")
replace(a,b)
replace("    events = [json.loads(line) for line in checked(plan['schedule']).read_bytes().splitlines() if line.strip()]\n    events_sha256 = hashlib.sha256(canonical(events)).hexdigest()", "    seed_events = {}\n    for seed in SEEDS:\n        selected_inputs = inputs_for_seed(plan, seed)\n        events = [json.loads(line) for line in checked(selected_inputs['schedule']).read_bytes().splitlines() if line.strip()]\n        seed_events[seed] = (events, hashlib.sha256(canonical(events)).hexdigest())")
replace("    for job, evidence in zip(plan['jobs'], receipt['jobs']):\n        root = run / job['id']", "    for job, evidence in zip(plan['jobs'], receipt['jobs']):\n        selected_inputs = inputs_for_seed(plan, job['seed'])\n        events, events_sha256 = seed_events[job['seed']]\n        if 'seed_inputs' in plan and evidence.get('seed_inputs') != selected_inputs:\n            raise ValueError('trial per-seed inputs differ')\n        root = run / job['id']")
tree=ast.parse(s);n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='freeze_scan');lines=s.splitlines(keepends=True);a=''.join(lines[n.lineno-1:n.end_lineno]);b=a
for key in ['cache_manifest','gt_manifest']:b=b.replace("plan['"+key+"']","selected_inputs['"+key+"']")
b=b.replace("    write(output / 'receipt.json', result)", "    if 'seed_inputs' in plan:\n        result.update(seed_inputs=copy.deepcopy(plan['seed_inputs']), seed_specific_inputs_checked=True)\n    write(output / 'receipt.json', result)")
replace(a,b)
compile(s,'scan_paper_resources_seed_inputs_candidate.py','exec');path=root/'scan_paper_resources_seed_inputs_candidate.py';path.write_text(s)
old={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(original).body if isinstance(n,ast.FunctionDef)};new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
allowed={'bindings','validate_plan_source','plan_scan','run_scan','freeze_scan'};changed={n for n in old if old[n]!=new[n]};assert changed==allowed,changed
report=dict(original_SHA256=hashlib.sha256(original).hexdigest(),candidate_SHA256=hashlib.sha256(s.encode()).hexdigest(),candidate_bytes=len(s.encode()),changed_functions=sorted(changed),added_helpers=sorted(set(new)-set(old)),unchanged_functions=sorted(n for n in old if old[n]==new[n]),actual_model_or_scan_execution=False)
(root/'source-change-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source_base64=base64.b64encode(s.encode()).decode())))
