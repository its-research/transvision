"""Explicit resource repetitions, independent of trained model seeds.

Measurement plans retain every repeat and cannot freeze an optimum.
The original candidate bytes and trained checkpoint bindings are unchanged.
"""
import copy

def expand_measurement_repeats(spec, repeats=3):
    if type(repeats) is not int or repeats < 3:
        raise ValueError('at least three resource repeats per configuration and seed required')
    if spec.get('measurement_only') is not True:
        raise ValueError('repeat preparation currently requires measurement-only mode')
    result = copy.deepcopy(spec)
    candidates = []
    bindings = []
    names = set()
    for candidate in spec['candidates']:
        if candidate['name'] in names:
            raise ValueError('duplicate original candidate')
        names.add(candidate['name'])
        for repeat in range(1, repeats + 1):
            item = copy.deepcopy(candidate)
            item['name'] = candidate['name'] + '-resource-repeat-' + str(repeat)
            candidates.append(item)
            for seed in spec['seeds']:
                bindings.append(dict(job_id=item['name'] + '-' + str(seed), original_candidate=candidate['name'], trained_seed=seed, resource_repeat=repeat, configuration=copy.deepcopy(candidate['configuration'])))
    if not candidates or len({x['job_id'] for x in bindings}) != len(bindings):
        raise ValueError('nonempty distinct repetition bindings required')
    result['candidates'] = candidates
    return result, bindings
