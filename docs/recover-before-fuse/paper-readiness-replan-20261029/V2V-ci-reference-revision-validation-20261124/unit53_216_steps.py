"""Record successful event, component and CI steps without changing numerical checks."""
import ast
import inspect
import json
from pathlib import Path
import sys
import time

ATTEMPT = 'ssh216-unit53-ci-steps-20261126'


class Steps:
    def __init__(self, path, *, attempt=ATTEMPT, rank=None):
        self.stream = path.open('x', buffering=1)
        self.attempt = attempt
        self.rank = rank
        self.sequence = 0
        self.ci_steps = 0
        self.histories = 0
        self.events = 0
        self.components = 0
        self.history = {}

    def emit(self, kind, **fields):
        if kind == 'event_complete':
            self.events += 1
            assert self.events == fields['events']
        elif kind == 'history_start':
            self.history = dict(component=fields['component'], handle=fields['handle'],
                                history_ci_steps=fields['history_ci_steps'])
            self.history_steps = 0
            return
        elif kind == 'ci_step_complete':
            self.history_steps += 1
            self.ci_steps += 1
            assert fields['ci_step'] == self.history_steps <= self.history['history_ci_steps']
            fields.update(self.history, ci_steps=self.ci_steps)
        elif kind == 'history_complete':
            assert self.history_steps == self.history['history_ci_steps']
            self.histories += 1
            fields.update(self.history, histories=self.histories, ci_steps=self.ci_steps)
            self.history = {}
        elif kind == 'component_complete':
            self.components += 1
            fields.update(components=self.components, histories=self.histories, ci_steps=self.ci_steps)
        self.sequence += 1
        self.stream.write(json.dumps(dict(attempt=self.attempt, rank=self.rank, sequence=self.sequence, kind=kind,
                                          unix_ns=time.time_ns(), **fields),
                                     separators=(',', ':'), allow_nan=False) + '\n')

    def finish(self, report):
        assert self.events == report['inputs']['events']
        assert self.histories == report['late_histories']
        assert self.ci_steps == report['logical_late_ci_steps']
        self.emit('review_complete', events=self.events, components=self.components,
                  histories=self.histories, ci_steps=self.ci_steps)

    def close(self):
        self.stream.close()


def instrument(module, name, hooks, emit):
    function = getattr(module, name)
    original = inspect.getsource(function)
    patched = original
    for anchor, instruction, before in hooks:
        lines = patched.splitlines(keepends=True)
        indexes = [i for i, line in enumerate(lines) if line.strip() == anchor]
        assert len(indexes) == 1, (name, anchor)
        i = indexes[0]
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        lines.insert(i if before else i + 1, indent + instruction + '\n')
        patched = ''.join(lines)
    tree = ast.parse(patched)

    class RemoveLog(ast.NodeTransformer):
        def visit_Expr(self, node):
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == '_step_log'):
                return None
            return node

    assert ast.dump(RemoveLog().visit(ast.parse(patched))) == ast.dump(ast.parse(original))
    module.__dict__['_step_log'] = emit
    exec(compile(tree, inspect.getsourcefile(function), 'exec'), module.__dict__)


def install(resumed, direct, charges, late, emit):
    instrument(direct, 'input_and_factor_history', [
        ('event_count += 1', "_step_log('event_complete', ordinal=ordinal, events=event_count, factor_rows=count)", False),
    ], emit)
    instrument(charges, 'inspect', [
        ("row = inspect_component(db, component, charges[component])", "_step_log('census_component_start', component=component, total_components=len(catalog))", True),
        ("rows.append(dict(live=bool(live), **row))", "_step_log('census_component_complete', component=component, components=len(rows), total_components=len(catalog), retained_states=row['retained_states'], late_histories=row['late_histories'])", False),
    ], emit)
    instrument(late, 'replay_one', [
        ('prev=row', "_step_log('ci_step_complete', ci_step=index)", False),
    ], emit)
    resumed.input_and_factor_history = direct.input_and_factor_history
    resumed.inspect = charges.inspect
    resumed.replay_one = late.replay_one
    instrument(resumed, 'scan_resumed', [
        ("inputs = input_and_factor_history(db,case,physical,math_env['np'])", "_step_log('event_phase_start', total_events=case['events'], total_factor_rows=case['expected_original_factor_rows'])", True),
        ('census = inspect(db,case)', "_step_log('census_phase_start')", True),
        ("assert counts['retained_states'] == receipt['retained_states']", "_step_log('ci_phase_start', total_components=census['components'], total_histories=counts['late_histories'], total_ci_steps=counts['late_history_steps']-counts['late_histories'])", False),
        ('assert type(component) is int and component > 0', "_step_log('component_start', component=component, total_histories=row['late_histories'], total_ci_steps=row['late_history_steps']-row['late_histories'])", False),
        ('mm,mc,exact = replay_one(history,json.loads(payload),config,math_env,observe)', "_step_log('history_start', component=component, handle=handle, history_ci_steps=len(history)-1)", True),
        ("totals['non_bitwise_states'] += int(not exact)", "_step_log('history_complete', exact=exact)", False),
        ('totals.update(histories=histories,ci_steps=steps-histories)', "_step_log('component_complete', component=component, component_histories=histories, component_ci_steps=steps-histories)", False),
    ], emit)


def main():
    registered_case = Path(sys.argv[1]).resolve(strict=True)
    assert registered_case.name == 'resumed_ci_case.py'
    sys.path.insert(0, str(registered_case.parent))
    import resumed_ci_case as resumed
    import direct_ci_case as direct
    import scan_ci_state_charges as charges
    import verify_late_ci_histories as late
    assert Path(resumed.__file__).resolve() == registered_case
    sys.argv = sys.argv[1:]
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    steps = Steps(Path('/result/steps.jsonl'))
    try:
        install(resumed, direct, charges, late, steps.emit)
        steps.emit('review_start', unit=53)
        resumed.main()
        steps.finish(json.loads(output.read_bytes()))
    except BaseException as exc:
        steps.emit('review_failed', error=type(exc).__name__)
        raise
    finally:
        steps.close()


if __name__ == '__main__':
    main()
