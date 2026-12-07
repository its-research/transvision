from pathlib import Path
import ast,hashlib,json,base64
r=Path('/home/lbin/rbf-seed-aware-resource-scan-candidate-20261102');q=r/'scan_paper_resources_seed_inputs_candidate.py';s=q.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='0c9c735b32bf31d5f98917d8ce585012451914d5d95f3799103d9a1fb74694d8'
def change(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
helper='''def repeat_ids(plan):
    """Seeds and repeated resource measurements remain separate dimensions."""
    if 'seed_inputs' not in plan:
        if 'measurement_repetitions' in plan:
            raise ValueError('explicit repeats require the seed-input plan version')
        return (None,)
    count = plan.get('measurement_repetitions')
    if type(count) is not int or count < 3:
        raise ValueError('at least three explicit measurement repetitions required')
    return tuple(range(1, count + 1))


'''
change('def plan_kind(plan):',helper+'def plan_kind(plan):')
change("    inputs = [value for seed", "    repeat_ids(plan)\n    inputs = [value for seed")
a="            jobs.append(dict(id=name + '-' + str(seed), candidate=name, seed=seed, configuration=configuration, checkpoint=identity, priority=priority))"
b="""            for repetition in repeat_ids(spec):
                job = dict(id=name + '-' + str(seed), candidate=name, seed=seed, configuration=configuration, checkpoint=identity, priority=priority)
                if repetition is not None:
                    job.update(id=job['id'] + '-r' + str(repetition), repetition=repetition)
                jobs.append(job)"""
change(a,b)
change("result['seed_inputs'] = copy.deepcopy(spec['seed_inputs'])", "result['seed_inputs'] = copy.deepcopy(spec['seed_inputs'])\n        result['measurement_repetitions'] = spec['measurement_repetitions']")
change("completed[-1]['seed_inputs'] = copy.deepcopy(selected_inputs)","completed[-1]['seed_inputs'] = copy.deepcopy(selected_inputs)\n                completed[-1]['repetition'] = job['repetition']")
change("if 'seed_inputs' in plan and evidence.get('seed_inputs') != selected_inputs:","if 'seed_inputs' in plan and (evidence.get('seed_inputs') != selected_inputs or evidence.get('repetition') != job['repetition']):")
a="""        candidates.setdefault(job['candidate'], []).append(
            dict(seed=job['seed'], score=score, measured={k: values[k]
                                                          for k in plan['constraints']}, feasible=all(values[k] <= limit for k, limit in plan['constraints'].items())))"""
b="""        row = dict(seed=job['seed'], score=score, measured={k: values[k]
                                                          for k in plan['constraints']}, feasible=all(values[k] <= limit for k, limit in plan['constraints'].items()))
        if 'seed_inputs' in plan:
            row['repetition'] = job['repetition']
        candidates.setdefault(job['candidate'], []).append(row)"""
change(a,b)
change("        if sorted(r['seed'] for r in rows) != list(SEEDS):\n            raise ValueError('missing three-seed candidate results')", """        if 'seed_inputs' in plan:
            expected = [(seed, rep) for seed in SEEDS for rep in repeat_ids(plan)]
            if sorted((r['seed'], r['repetition']) for r in rows) != expected:
                raise ValueError('missing or duplicated seed/repetition candidate results')
        elif sorted(r['seed'] for r in rows) != list(SEEDS):
            raise ValueError('missing three-seed candidate results')""")
change("result.update(seed_inputs=copy.deepcopy(plan['seed_inputs']), seed_specific_inputs_checked=True)","result.update(seed_inputs=copy.deepcopy(plan['seed_inputs']), measurement_repetitions=plan['measurement_repetitions'], seed_specific_inputs_checked=True)")
compile(s,q.name,'exec');new=r/'scan_paper_resources_seed_inputs_repetitions_candidate.py';new.write_text(s)
original=(r/'original.py').read_bytes();old={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(original).body if isinstance(n,ast.FunctionDef)};cur={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
changed={n for n in old if cur[n]!=old[n]};assert changed=={'bindings','validate_plan_source','plan_scan','run_scan','freeze_scan'}
report=dict(original_SHA256=hashlib.sha256(original).hexdigest(),candidate_SHA256=hashlib.sha256(s.encode()).hexdigest(),candidate_bytes=len(s.encode()),changed_functions=sorted(changed),added_helpers=sorted(set(cur)-set(old)),unchanged_functions=sorted(n for n in old if cur[n]==old[n]),minimum_explicit_measurement_repetitions=3,actual_model_or_scan_execution=False)
(r/'source-change-report-v2.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source_base64=base64.b64encode(s.encode()).decode())))
