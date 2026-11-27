"""Prepare index25 mounts; never run the join before the real index24."""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
P = '/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    old = json.loads((ROOT / '0094-index24-mount-plan.json').read_bytes())
    assert old['entry_SHA256'] == '5640da37cd281b81840d63d312d068199e23e3b7c913badaad7aa8b8192c65d2'
    assert sha(ROOT / 'audit_0010_composite.py') == '574d48aa0ed057552e14dea73a947cb07f53d8284a749cefcaddf532e4f2a8f9'
    entry = ROOT / 'join0010_composite_index25.py'
    for name in [entry.name, 'archive_0010_evidence_on112.py', 'run_0010_index_on112.py']:
        compile((ROOT / name).read_bytes(), name, 'exec')
    mounts = copy.deepcopy(old['mounts'])
    previous_write = [m for m in mounts if not m['readonly']]
    assert len(previous_write) == 1 and previous_write[0]['source'] == str(ROOT / 'index24-output')
    previous_write[0]['readonly'] = True
    collection = ROOT / '0010-composite-collection-container-output/collection-once'
    out = P + '/0010-composite-index-join-on112-20261110'
    mounts += [dict(source=str(ROOT / 'index25-output'), destination=out, readonly=False),
               dict(source=str(collection / 'readback'), destination=out + '/readback', readonly=True),
               dict(source=str(collection / 'all-small-files-SHA-readback.json'),
                    destination=out + '/all-small-files-SHA-readback.json', readonly=True)]
    assert len({m['destination'] for m in mounts}) == len(mounts)
    assert [m['source'] for m in mounts if not m['readonly']] == [str(ROOT / 'index25-output')]
    unchanged = copy.deepcopy(mounts[:-3])
    next(m for m in unchanged if m['source'] == str(ROOT / 'index24-output'))['readonly'] = False
    assert unchanged == old['mounts']
    plan = dict(at=datetime.datetime.now().astimezone().isoformat(), image=old['image'], mounts=mounts,
                entry=str(entry), entry_SHA256=sha(entry), new_output=out,
                prior=P + '/0094-index-join-on112-20261110/original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json',
                actual_runtime_SHA_arguments_required=['prior', 'source7', 'collection', 'external', 'client'],
                original_numeric_failure_preserved=True, factor_repair_terminal_required=True,
                all_prior_mounts_retained_readonly=True, only_new_index_output_writable=True,
                automatic_retry=False, full46_accepted=False, formal_join_executed=False)
    save(ROOT / '0010-index25-mount-plan.json', plan)
    proof = dict(at=plan['at'], entry_SHA256=sha(entry), adapter_SHA256=sha(ROOT / 'audit_0010_composite.py'),
                 mount_plan_SHA256=sha(ROOT / '0010-index25-mount-plan.json'),
                 all_original_index24_mounts_preserved=True, index24_output_changed_to_readonly=True,
                 original_checked_prior_and_joined_index_source_unchanged=True,
                 real_index24_and_collection_and_external_evidence_required=True,
                 original_six_oracles_reexecuted=False, Task_created=False, formal_index_advanced=False)
    save(ROOT / '0010-index25-preparation.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
