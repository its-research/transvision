"""Build a hash-bound revision of the qualified four-process fresh-history checker."""
import ast
import json
from prepare_control_census import ROOT, digest


def sources():
    cfg = json.loads((ROOT/'project-acceptance-reference.json').read_bytes())
    parallel = ROOT.parent/'V2V-fresh-state-multicore-20261125'
    qualification = json.loads((parallel/'cpu4-qualification.json').read_bytes())
    assert qualification['complete_unit0_parallel_control_passed']
    original = (ROOT.parent.parent/'V2V-fresh-state-query-cache-candidate-20261027'/'oracle_query_cache_candidate.py').read_text()
    original_sha = digest(original.encode())
    assert original_sha == qualification['frozen_numeric_oracle_sha256']
    control = (ROOT/'ci-control.py').read_text()
    assert digest(control.encode()) == cfg['sources']['ci-control.py']
    fit, = [f for f in ast.parse(control).body if isinstance(f, ast.FunctionDef) and f.name=='fit']
    assert original.count('        mean = np.linalg.solve(info, vector)') == 1
    assert original.count('        mean[6] = wrap(mean[6])') == 1
    revised = original.replace('        mean = np.linalg.solve(info, vector)',
        '        prior_mean, prior_cov = mean, cov\n        mean = np.linalg.solve(info, vector)').replace(
        '        mean[6] = wrap(mean[6])',
        '''        assert weight == 0.5
        if np.any(mean[3:6] <= 0):
            mean, cov = fit(prior_mean, prior_cov, observation, np.asarray(row['covariance']), weight)
        mean[6] = wrap(mean[6])''')
    revised += '\n' + ast.get_source_segment(control, fit) + '\n'
    engine = (parallel/'parallel_fresh_state.py').read_text()
    assert digest(engine.encode()) == qualification['parallel_sources']['parallel_fresh_state.py']
    assert engine.count(original_sha) == 1
    engine = engine.replace(original_sha, digest(revised.encode()))
    files = dict(revised_oracle=revised, parallel_fresh_state=engine,
                 runtime_readonly=(ROOT/'runtime_readonly.py').read_text(),
                 revised_fresh_driver=(ROOT/'revised_fresh_driver.py').read_text())
    assert digest(files['runtime_readonly'].encode()) == 'ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a'
    for name, src in files.items():
        compile(src, name+'.py', 'exec')
    return {name+'.py': src for name,src in files.items()}
