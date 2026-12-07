"""Correct two handwritten subtotal expectations from the frozen actual reports.

Preserve every superseded preparation byte. No index has been executed and no
scientific predicate, report, source, tolerance or qualified index is changed.
"""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    for name in ['0094-index24-launch-once.json', '0010-index25-launch-once.json',
                 '0008-index26-launch-once.json', '0010-collection-archive-manifest.json',
                 '0008-collection-archive-manifest.json']:
        assert not (ROOT / name).exists(), 'Only unused preparations may be corrected'
    prior_name = Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/0040-index-join-on112-20261106/original1337-twentythree-targets-twentythree-factors-current-source-join-20261106.json')
    mounts = json.loads((ROOT / '0094-index24-mount-plan.json').read_bytes())['mounts']
    matches = [m for m in mounts if prior_name.is_relative_to(m['destination'])]
    mount = max(matches, key=lambda m:len(m['destination']))
    prior_path = Path(mount['source']) / prior_name.relative_to(mount['destination'])
    paths = {'index23':prior_path,
             '0094':Path('/home/lbin/rbf0094-validated-cache8-once-20261109/output/verification/sequence-numeric-result.json'),
             '0010':Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029/output/verification/sequence-numeric-result.json')}
    pins = {'index23':'7f4c2aa0f6c9833c76a5922b7a9d0c581102b6fc86a50031a3a092b4ec8d7eb7',
            '0094':'b88c6e223f9399d59414e9bc7db3a05febb40b308dace67edaaff6888f22a933',
            '0010':'5a58086b49a7f99952f7bcc666679ea1e967b4bd218954a271f677c6226dc5f6'}
    source = {}
    for key, path in paths.items():
        raw = path.read_bytes()
        assert digest(raw) == pins[key]
        source[key] = json.loads(raw)
    counts = {'index23':source['index23']['full_scoped_qualified_labels'],
              '0094':source['0094']['numeric']['targets']['labels'],
              '0010':source['0010']['numeric']['targets']['labels']}
    assert counts == {'index23':2467556, '0094':111154, '0010':148075}
    counts['index24'] = counts['index23'] + counts['0094']
    counts['index25'] = counts['index24'] + counts['0010']
    changes = {'run_0094_index_on112.py':('2588710',str(counts['index24']),2),
               'join0010_composite_index25.py':('2736785',str(counts['index25']),1),
               'run_0010_index_on112.py':('2736785',str(counts['index25']),1),
               'join0008_clearml_index26.py':('2736785',str(counts['index25']),1)}
    names = [*changes, 'prepare_0008_index.py', '0010-index25-mount-plan.json',
             '0010-index25-preparation.json', '0008-index26-mount-plan.json', '0008-index26-preparation.json']
    before = {name:(ROOT / name).read_bytes() for name in names}
    assert digest(before['0010-index25-mount-plan.json']) == 'aee9c05c43838592b651fe32c4894efdb57b4cda1777fda7b6afabefaa39b4d9'
    assert digest(before['0008-index26-mount-plan.json']) == '6a751c0f177475718d93a32752c20bca33fc2eb495a4d6220926b8a132b91561'
    after = copy.deepcopy(before)
    for name, (old, new, number) in changes.items():
        assert after[name].count(old.encode()) == number
        after[name] = after[name].replace(old.encode(), new.encode())
        assert after[name].replace(new.encode(), old.encode()) == before[name]
    now = datetime.datetime.now().astimezone().isoformat()
    plan25 = json.loads(before['0010-index25-mount-plan.json'])
    old_join25 = plan25['entry_SHA256']
    assert old_join25 == digest(before['join0010_composite_index25.py'])
    plan25['entry_SHA256'] = digest(after['join0010_composite_index25.py'])
    after['0010-index25-mount-plan.json'] = encoded(plan25)
    prep25 = json.loads(before['0010-index25-preparation.json'])
    prep25.update(entry_SHA256=plan25['entry_SHA256'], mount_plan_SHA256=digest(after['0010-index25-mount-plan.json']),
                  count_expectation_corrected_at=now, superseded_preparation_SHA256=digest(before['0010-index25-preparation.json']))
    after['0010-index25-preparation.json'] = encoded(prep25)
    prep_script = before['prepare_0008_index.py'].decode()
    for old, new in [(digest(before['0010-index25-mount-plan.json']),digest(after['0010-index25-mount-plan.json'])),
                     (old_join25,plan25['entry_SHA256'])]:
        assert prep_script.count(old) == 1
        prep_script = prep_script.replace(old, new)
    after['prepare_0008_index.py'] = prep_script.encode()
    plan26 = json.loads(before['0008-index26-mount-plan.json'])
    assert plan26['entry_SHA256'] == digest(before['join0008_clearml_index26.py'])
    plan26['entry_SHA256'] = digest(after['join0008_clearml_index26.py'])
    after['0008-index26-mount-plan.json'] = encoded(plan26)
    prep26 = json.loads(before['0008-index26-preparation.json'])
    prep26['script_SHA256']['join0008_clearml_index26.py'] = plan26['entry_SHA256']
    prep26.update(entry_SHA256=plan26['entry_SHA256'], mount_plan_SHA256=digest(after['0008-index26-mount-plan.json']),
                  count_expectation_corrected_at=now, superseded_preparation_SHA256=digest(before['0008-index26-preparation.json']))
    after['0008-index26-preparation.json'] = encoded(prep26)
    for name, raw in after.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
        else:
            json.loads(raw)
    backup = ROOT / 'unused-index-label-totals-before-correction-20261110'
    backup.mkdir(exist_ok=False)
    for name, raw in before.items():
        with (backup / name).open('xb') as stream:
            stream.write(raw)
    for name, raw in after.items():
        assert (ROOT / name).read_bytes() == before[name]
        (ROOT / name).write_bytes(raw)
    proof = dict(at=now, actual_source_pins={k:dict(path=str(paths[k]),sha256=v) for k,v in pins.items()},
                 labels=counts, before_SHA256={n:digest(v) for n,v in before.items()},
                 after_SHA256={n:digest(v) for n,v in after.items()}, all_superseded_preparation_bytes_preserved=str(backup),
                 existing_qualified_indices_unchanged=True, original_numeric_reports_unchanged=True,
                 original_six_predicates_and_factor_tolerances_unchanged=True,
                 original_index24_join_dynamic_addition_was_already_correct=True,
                 any_formal_join_executed=False, Mac_SHA_or_numeric_computation=False)
    with (ROOT / 'index-label-total-correction-on112.json').open('xb') as stream:
        stream.write(encoded(proof))
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
