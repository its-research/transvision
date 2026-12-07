"""New decoder verifier software checks over sealed output, no production rerun."""
from decimal import Decimal, localcontext
from pathlib import Path
import copy, itertools, json, sqlite3, time
from decoder import verify_database, verify_summary, replay_search, make_problem, legal_roots, path_from_prefixes, sha, close

R = Path('/Volumes/Data/test/recover-before-fuse')
D = Path(__file__).parent
O = R / 'artifacts/rbf-independent-legal-action-search-software-gate-v1-20261002'


def brute_actions(support, slots):
    result = {}
    for action in itertools.product(*support):
        try:
            roots = legal_roots(action, support, slots)
        except AssertionError:
            continue
        result[action] = roots
    assert result
    return result


def exact_conditional(support, slots, active, weights, indices):
    actions = brute_actions(support, slots)
    active_roots = [legal_roots(a, support, slots) for a in active]
    with localcontext() as context:
        context.prec = 90
        shift = max(weights)
        mass = [(Decimal.from_float(w) - Decimal.from_float(shift)).exp() for w in weights]
        total = sum(mass)
        risks = {action: sum((p * Decimal(sum(roots[i] != ar[i] for i in indices)) for ar, p in zip(active_roots, mass)), Decimal(0)) / total / max(1, len(indices)) for action, roots in actions.items()}
    return risks


def main():
    assert not O.exists()
    O.mkdir(parents=True)
    start = time.monotonic()
    results, exact, bounded, mutations = [], [], [], []
    sources = {p.name: sha(p) for p in D.glob('*.py')}
    try:
        selected = None
        for role, directory in [('interface', 'rbf-exclusive-frontier-CPU-interface-v1-20261002'),
                                ('recovery', 'rbf-exclusive-frontier-causal-recovery-CPU-v1-20261002')]:
            base = R / 'artifacts' / directory
            matrix = json.loads((base / 'interface-matrix.json').read_text())
            proof = json.loads((base / 'acceptance.json').read_text())
            artifacts = proof['artifacts'] if role == 'interface' else proof['registered_artifacts']
            assert sha(base / 'interface-matrix.json') == artifacts['interface-matrix']['sha256']
            for case in matrix['cases']:
                dbpath = base / 'unpack/case-databases' / case['database']['path']
                result = verify_database(dbpath, case['database']['sha256'])
                results.append(dict(key=case['key'], role=role, **result))
                # The new risk/search receipt, unlike the earlier mass gate,
                # explicitly checks conditional optimality and stop semantics.
                db = sqlite3.connect(dbpath.resolve().as_uri() + '?mode=ro', uri=True)
                for snap in case['snapshots']:
                    for s in snap['audit']['components']:
                        c, n = s['component'], s['nodes']
                        slots = list(db.execute(f'SELECT source,frame FROM pc{c}_observations ORDER BY i'))[:n]
                        support = [[] for x in slots]
                        for i, p in db.execute(f'SELECT i,p FROM pc{c}_potentials WHERE i<? ORDER BY i,p', (n,)):
                            support[i].append(p)
                        support = tuple(tuple(row) for row in support)
                        prefixes = {h: (p, depth, choice) for h, p, depth, choice in db.execute(f'SELECT h,parent,depth,choice FROM pc{c}_prefixes')}
                        active = tuple(path_from_prefixes(prefixes, r['handle']) for r in s['active'])
                        weights = tuple(r['log_weight'] for r in s['active'])
                        output = path_from_prefixes(prefixes, s['output_handle'])
                        risk = exact_conditional(support, slots, active, weights, tuple(s['decision_indices']))
                        optimum = min(risk.values())
                        decision = s['decision']
                        close(decision['conditional_risk'], float(risk[output]))
                        assert Decimal.from_float(decision['relaxed_bayes_lower']) <= optimum + Decimal('1e-10')
                        if decision['action_search_complete']:
                            close(decision['conditional_risk'], float(optimum))
                        assert float(risk[output] - optimum) <= decision['optimization_gap'] + 1e-10
                        exact.append(dict(legal_parent_actions=len(risk), complete=decision['action_search_complete'],
                                          outside_active=decision['selected_outside_active']))
                        if len(active) > 1 and n == 5 and len(s['decision_indices']) == 5 and selected is None:
                            selected = (s, support, slots, prefixes, active, weights, risk)
                db.close()
                if len(results) % 24 == 0:
                    done = len(results)
                    print(json.dumps(dict(stage='new_independent_action_search_software_gate', completed_cases=done,
                                          total_cases=297, ETA_seconds=(time.monotonic()-start)*(297-done)/done)), flush=True)
        assert len(results) == 297 and sum(r['events'] for r in results) == 1548
        assert selected is not None
        s, support, slots, prefixes, active, weights, exact_risk = selected
        indices = tuple(s['decision_indices'])
        # Deliberately bounded software inputs are verifier unit checks only.
        # They are not fresh tracker experiments and no accepted output changes.
        for budget, cap in itertools.product((0, 1, 2, 8, 4096), (1, 2, 8, 8192)):
            search = replay_search(support, slots, active, weights, indices, budget, cap)
            optimum = float(min(exact_risk.values()))
            close(search['conditional_risk'], float(exact_risk[search['action']]))
            assert search['relaxed_bayes_lower'] <= optimum + 1e-10
            assert search['action_search_steps'] <= budget and search['maximum_queue'] <= cap
            assert search['conditional_risk'] - optimum <= search['optimization_gap'] + 1e-10
            if search['action_search_complete']:
                close(search['conditional_risk'], optimum)
            bounded.append(dict(budget=budget, cap=cap, **{k:v for k,v in search.items() if k not in ('action','roots')}))
        for kind in ('wrong_conditional_risk', 'wrong_lower', 'wrong_gap', 'wrong_steps', 'wrong_complete',
                     'wrong_outside_active', 'missing_selected_state', 'illegal_output_parent_support'):
            changed = copy.deepcopy(s)
            new_prefixes = dict(prefixes)
            d = changed['decision']
            if kind == 'wrong_conditional_risk': d['conditional_risk'] += .25
            elif kind == 'wrong_lower': d['relaxed_bayes_lower'] += .25
            elif kind == 'wrong_gap': d['optimization_gap'] += .25
            elif kind == 'wrong_steps': d['action_search_steps'] += 1
            elif kind == 'wrong_complete': d['action_search_complete'] = not d['action_search_complete']
            elif kind == 'wrong_outside_active': d['selected_outside_active'] = not d['selected_outside_active']
            elif kind == 'missing_selected_state': changed['branches'] = [r for r in changed['branches'] if r['handle'] != changed['output_handle']]
            elif kind == 'illegal_output_parent_support':
                parent, depth, choice = new_prefixes[changed['output_handle']]
                new_prefixes[changed['output_handle']] = (parent, depth, depth)
            try:
                verify_summary(changed, support, slots, new_prefixes, 4096, 8192, changed['eta_upper'])
            except AssertionError:
                mutations.append(kind)
            else:
                raise AssertionError('corrupted decoder semantics accepted: ' + kind)
        assert len(mutations) == 8
        assert sources == {p.name: sha(p) for p in D.glob('*.py')}
        report = dict(kind='rbf_independent_full_legal_action_search_verifier_software_gate_v1', sources=sources,
                      completed_cases=297, completed_events=1548,
                      component_decisions=sum(r['component_decisions'] for r in results),
                      retained_conditioned_risk_Decimal90_exhaustive_checks=len(exact),
                      enumerated_raw_legal_parent_actions=sum(r['legal_parent_actions'] for r in exact),
                      actions_outside_retained_classes=sum(r['actions_outside_retained_classes'] for r in results),
                      bounded_stop_software_checks=bounded, rejection_mutations=mutations,
                      max_abs_arithmetic_error=max(r['max_abs_arithmetic_error'] for r in results),
                      production_rerun=False, exact_full_model_posterior_mass_recheck=False,
                      real_cohort_admitted=False, full_Stage2_complete=False, complete_online_method_accepted=False,
                      paper_performance_complete=False, atol=1e-8, rtol=1e-8,
                      elapsed_seconds=time.monotonic()-start)
        (O / 'software-gate.json').write_text(json.dumps(report, indent=2)+'\n')
        (O / 'case-results.json').write_text(json.dumps(results)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k != 'bounded_stop_software_checks'}), flush=True)
    except BaseException as e:
        (O / 'failure.json').write_text(json.dumps(dict(type=type(e).__name__, message=str(e), completed_cases=len(results),
                                                   real_cohort_admitted=False, production_rerun=False), indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
