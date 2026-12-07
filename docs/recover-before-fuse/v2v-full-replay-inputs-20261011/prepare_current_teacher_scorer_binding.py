"""Prepare new scorer entry revisions; no network or experiment execution."""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = '2642a57055da45d19d817b131d84fac1'
CURRENT = '75f081a82a3a4d4eb115437c2e27e69c'


def spec(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def teacher_assignment(tree):
    matches = [n for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'TEACHER' for t in n.targets)]
    assert len(matches) == 1 and isinstance(matches[0].value, ast.Constant)
    return matches[0]


def write_new(path, data):
    if path.exists():
        assert path.read_bytes() == data, str(path)
    else:
        with path.open('xb') as stream:
            stream.write(data)


def main():
    results = []
    for seed in (1337, 3407):
        original = HERE / f'full-scorer-seed{seed}-candidate-20261021/storage-optimized'
        recipe_path = original / 'prepared-submission.json'
        recipe = json.loads(recipe_path.read_text())
        source = Path(recipe['bootstrap_path'])
        assert spec(source)['sha256'] == recipe['recipe']['bootstrap_sha256']
        text = source.read_text()
        assert text.count(f"TEACHER='{OLD}'") == 1
        changed = text.replace(f"TEACHER='{OLD}'", f"TEACHER='{CURRENT}'")
        before, after = ast.parse(text), ast.parse(changed)
        assert teacher_assignment(before).value.value == OLD
        assert teacher_assignment(after).value.value == CURRENT
        teacher_assignment(after).value.value = OLD
        assert ast.dump(before) == ast.dump(after), 'change outside teacher binding'
        plan = json.loads(Path(recipe['upload_files']['qualification-plan']).read_text())
        assert not any('bootstrap' in n for n in plan['payload_members'])
        assert plan['storage_contract'] == recipe['storage_contract']
        assert plan['storage_contract']['teacher_reserve_bytes'] == 454501766510
        assert plan['storage_contract']['conservative_required_free_bytes'] > 454501766510
        target = original / 'current-teacher-binding'
        target.mkdir(exist_ok=True)
        entry = target / source.name
        write_new(entry, changed.encode())
        evidence = dict(seed=seed, original_recipe=spec(recipe_path), original_entry=spec(source),
                        revised_entry=spec(entry), old_teacher=OLD, current_teacher=CURRENT,
                        AST_identical_except_teacher_constant=True,
                        original_input_assets_unchanged=True,
                        original_numerical_tolerance_unchanged=True,
                        original_resource_floor_unchanged=True,
                        prior_restoration_evidence_scope='Original source and input restoration; revised entry differs only in teacher task constant, no Linux reexecution claimed',
                        remote_task_created=False, resource_admitted=False)
        evidence_path = target / 'binding-evidence.json'
        write_new(evidence_path, (json.dumps(evidence, indent=2)+'\n').encode())
        revised = copy.deepcopy(recipe)
        revised['bootstrap_path'] = str(entry)
        revised['recipe']['bootstrap_sha256'] = spec(entry)['sha256']
        revised['preparation_evidence'].append(spec(evidence_path))
        revised['coexisting_teacher_task'] = CURRENT
        revised['pending_launch_conditions'].append('Recheck current teacher task identity and physical GPU binding at dispatch; this prepared binding is not live admission')
        for field in ('input_assets','upload_files','storage_contract','numeric_tolerance','model_binding'):
            assert revised[field] == recipe[field]
        revised_path = target / 'prepared-submission.json'
        write_new(revised_path, (json.dumps(revised, indent=2)+'\n').encode())
        results.append(dict(seed=seed, revised_recipe=spec(revised_path), evidence=spec(evidence_path)))
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  seeds=results, prepared_only=True, remote_mutations=False,
                  scientific_acceptance=False)
    (HERE/'remaining-seed-current-teacher-binding-20261021.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
