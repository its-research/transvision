"""Prepare index26 mounts without reading future or hypothetical results."""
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
    old_path = ROOT / '0010-index25-mount-plan.json'
    assert sha(old_path) == 'aee9c05c43838592b651fe32c4894efdb57b4cda1777fda7b6afabefaa39b4d9'
    old = json.loads(old_path.read_bytes())
    assert old['entry_SHA256'] == '1c283f6eb23bf471c896832c096459200e775382c9b5d9bf4a961abe14673d42'
    assert sha(ROOT / 'clearml_collection_transport_adapter.py') == '2a765f4ba79078152939b0127eee33c4ecd546d3e29e8c82fd742fa9d860d4c9'
    entry = ROOT / 'join0008_clearml_index26.py'
    scripts = [entry.name, 'archive_0008_evidence_on112.py', 'run_0008_index_on112.py']
    for name in scripts:
        compile((ROOT / name).read_bytes(), name, 'exec')
    mounts = copy.deepcopy(old['mounts'])
    previous_write = [m for m in mounts if not m['readonly']]
    assert len(previous_write) == 1 and previous_write[0]['source'] == str(ROOT / 'index25-output')
    previous_write[0]['readonly'] = True
    collection = ROOT / '0008-clearml-complete-readback-once'
    out = P + '/0008-clearml-index-join-on112-20261110'
    mounts += [dict(source=str(ROOT / 'index26-output'), destination=out, readonly=False),
               dict(source=str(collection / 'readback'), destination=out + '/readback', readonly=True),
               dict(source=str(collection / 'all-small-files-SHA-readback.json'),
                    destination=out + '/all-small-files-SHA-readback.json', readonly=True)]
    assert len({m['destination'] for m in mounts}) == len(mounts)
    assert [m['source'] for m in mounts if not m['readonly']] == [str(ROOT / 'index26-output')]
    unchanged = copy.deepcopy(mounts[:-3])
    next(m for m in unchanged if m['source'] == str(ROOT / 'index25-output'))['readonly'] = False
    assert unchanged == old['mounts']
    plan = dict(at=datetime.datetime.now().astimezone().isoformat(), image=old['image'], mounts=mounts,
                entry=str(entry), entry_SHA256=sha(entry), new_output=out,
                prior=P + '/0010-composite-index-join-on112-20261110/original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json',
                actual_runtime_SHA_arguments_required=['prior', 'source7', 'collection', 'external', 'client'],
                all_prior_mounts_retained_readonly=True, only_new_index_output_writable=True,
                automatic_retry=False, full46_accepted=False, formal_join_executed=False)
    save(ROOT / '0008-index26-mount-plan.json', plan)
    proof = dict(at=plan['at'], entry_SHA256=sha(entry), script_SHA256={name:sha(ROOT/name) for name in scripts},
                 adapter_SHA256=sha(ROOT / 'clearml_collection_transport_adapter.py'),
                 mount_plan_SHA256=sha(ROOT / '0008-index26-mount-plan.json'),
                 all_original_index25_mounts_preserved=True, index25_output_changed_to_readonly=True,
                 original_checked_prior_and_joined_index_source_unchanged=True,
                 actual_Task_and_full_source_output_readback_and_client_and_external_required=True,
                 original_six_oracles_reexecuted=False, Task_created=False, formal_index_advanced=False)
    save(ROOT / '0008-index26-preparation.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
