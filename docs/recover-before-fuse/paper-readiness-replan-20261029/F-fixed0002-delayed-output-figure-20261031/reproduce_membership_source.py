"""Rebuild the figure's eight membership values from its original bound sources."""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import json

HERE = Path(__file__).resolve().parent


def ref(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def rebuild(source):
    loaded = {}
    for name, pin in source['sources'].items():
        path = Path(pin['path'])
        assert ref(path) == pin
        loaded[name] = json.loads(path.read_bytes())
    helper = Path(source['original_support_predicate']['path'])
    assert ref(helper) == source['original_support_predicate']
    assert ref(helper)['sha256'] == '1b59d9176dabba0f50bd14647e535fb794e5bf0b7751aad803b75822e570b87e'
    fn = next(n for n in ast.parse(helper.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == 'supports')
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(helper), 'exec'), namespace)
    proof, lineage = loaded['byte_readback'], loaded['integer_lineage']
    pin = next(r for r in proof['raw_committed_event_payloads']['off'] if r['ordinal'] == 4)['audit']
    path = Path(pin['path'])
    assert ref(path) == pin
    component = next(c for c in json.loads(path.read_bytes())['components'] if c['component'] == 40)
    members = lineage['sides']['off']['event4-component40']['members']
    clauses = {}
    for indices, variants in component['historical_support']['clauses']:
        previous = [members[i] for i in indices]
        matched = [c for c in [38, 39] if previous == lineage['sides']['off'][
            'event3-component%d' % c]['members']]
        assert len(matched) == 1
        clauses[matched[0]] = (indices, variants)
    rows = []
    for c38, c39 in [(False, False), (True, False), (False, True), (True, True)]:
        used = [clauses[c] for c, enabled in [(38, c38), (39, c39)] if enabled]
        admitted = {}
        for side in ['main', 'off']:
            roots = lineage['sides'][side]['event4-component40']['direct_local_roots']
            value = all(tuple(roots[i] for i in indices) in {tuple(v) for v in variants}
                        for indices, variants in used)
            assert value == namespace['supports'](roots, used)
            admitted[side] = value
        rows.append(dict(keep_C38=c38, keep_C39=c39,
            recorded_main_class_in_history_support=admitted['main'],
            recorded_off_class_in_history_support=admitted['off'], counterfactual_replay_executed=False))
    result = copy.deepcopy(source)
    result['matrix'] = rows
    analysis = loaded['analysis']
    for event in [3, 4]:
        row = next(r for r in analysis['source_events'] if r['ordinal'] == event)
        observed = result['observed']['event%d' % event]
        assert observed['main_predictions'] == row['main_predictions']
        assert observed['off_predictions'] == row['off_predictions']
        assert observed['frame'] == row['event_id'].rsplit(':', 1)[-1]
    assert result['observed']['event3']['complete_prediction_bytes_equal']
    assert result['observed']['event4']['changed_common_track_payloads'] == len(
        analysis['source_events'][4]['changed_common_tracks'])
    assert loaded['independent_SQL_readback']['exact_off_clause_tuple_membership'] == dict(
        main=[False, False], off=[True, True])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = json.loads((HERE/'figure-source-data.json').read_bytes())
    result = rebuild(source)
    assert result == source
    if args.output:
        path = args.output.absolute()
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(dict(original_predicate_and_independent_membership_agree=True,
        figure_membership_values_reproduced=8, actual_event_counts_match=True,
        no_counterfactual_model_or_posterior_execution=True)))


if __name__ == '__main__':
    main()
