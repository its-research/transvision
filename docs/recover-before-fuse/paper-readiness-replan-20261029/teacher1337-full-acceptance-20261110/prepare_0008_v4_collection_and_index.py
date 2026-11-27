"""Bind future collection/index26 to the network-repair generation; preserve failed evidence."""
from pathlib import Path
import datetime
import hashlib
import json
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value, exclusive=True):
    with path.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert not (ROOT/'0008-index26-launch-once.json').exists()
    assert not (ROOT/'0008-clearml-v4-complete-readback-once').exists()
    producer = json.loads((ROOT/'0008-four-gpu-preparation-v4.json').read_bytes())
    assert producer['entry_SHA256'] == sha(ROOT/'sequence0008_four_gpu_entry_v4.py')
    assert producer['failed_Task_numerical_execution_started'] is False
    original = (ROOT/'collect_0008_clearml.py').read_text()
    old_sha = sha(ROOT/'collect_0008_clearml.py')
    assert old_sha == '031fb7b4996210ffaaa6a5a35974166d020b73acc921f8f08b909d821a98b9d1'
    changes = [('0008-clearml-complete-readback-once', '0008-clearml-v4-complete-readback-once'),
        ('0008-collection-preparation.json', '0008-collection-preparation-v4.json'),
        ('0008-four-gpu-attempt-once.json', '0008-cache-route-repair-attempt-once.json')]
    candidate = original
    for a, b in changes:
        assert candidate.count(a) == 1
        candidate = candidate.replace(a, b)
    restored = candidate
    for a, b in reversed(changes):
        restored = restored.replace(b, a)
    assert restored == original
    compile(candidate, 'collect_0008_clearml_v4.py', 'exec')
    collector = ROOT/'collect_0008_clearml_v4.py'
    with collector.open('x') as stream:
        stream.write(candidate)
    prepared = json.loads((ROOT/'0008-collection-preparation.json').read_bytes())
    prepared.pop('existing_dispatched_Task_id', None)
    prepared.update(collector_SHA256=sha(collector), producer_entry_SHA256=producer['entry_SHA256'],
        previous_failed_Task_id=producer['transport_repair_of_Task'],
        collector_path_mapping_only_full_reverse_bytes_equal=True,
        actual_completed_repair_Task_required=True, numeric_results_not_yet_collected=True)
    save(ROOT/'0008-collection-preparation-v4.json', prepared)
    names = ['join0008_clearml_index26.py', 'archive_0008_evidence_on112.py', 'prepare_0008_index.py',
             '0008-index26-mount-plan.json', '0008-index26-preparation.json']
    before = {name:(ROOT/name).read_bytes() for name in names}
    backup = ROOT/'0008-index26-before-cache-route-v4-20261110'
    backup.mkdir()
    for name, raw in before.items():
        with (backup/name).open('xb') as stream:
            stream.write(raw)
    join = before[names[0]].decode()
    assert join.count(old_sha) == 1 and join.count('collect_0008_clearml.py') == 1
    join = join.replace(old_sha, sha(collector)).replace('collect_0008_clearml.py', collector.name)
    join = join.replace(changes[0][0], changes[0][1])
    (ROOT/names[0]).write_text(join)
    archive = before[names[1]].decode()
    for a,b in changes + [('collect_0008_clearml.py', collector.name),
            ('0008-four-gpu-preparation-v3.json','0008-four-gpu-preparation-v4.json'),
            ('0008-four-gpu-synthetic-controls-v3.json','0008-four-gpu-synthetic-controls-v4.json'),
            ('sequence0008_four_gpu_entry_v3.py','sequence0008_four_gpu_entry_v4.py'),
            ('run_0008_four_gpu_v3.py','run_0008_four_gpu_v4.py')]:
        assert archive.count(a) == 1, a
        archive = archive.replace(a,b)
    needle = "        for name in controls:\n"
    assert archive.count(needle) == 1
    archive = archive.replace(needle,
        "        controls += ['explicit_cache_v2_transport.py', 'check_explicit_cache_v2_transport.py',\n"
        "                     '0008-failed-cache-route-external-full-readback.json',\n"
        "                     'cache-v2-explicit-route-full-readback-once/complete.json']\n" + needle)
    (ROOT/names[1]).write_text(archive)
    generator = before[names[2]].decode()
    assert generator.count(changes[0][0]) == 1
    (ROOT/names[2]).write_text(generator.replace(changes[0][0],changes[0][1]))
    for name in names[:3]:
        compile((ROOT/name).read_bytes(), name, 'exec')
    plan = json.loads(before[names[3]])
    for mount in plan['mounts']:
        mount['source'] = mount['source'].replace(changes[0][0],changes[0][1])
    plan['entry_SHA256'] = sha(ROOT/'join0008_clearml_index26.py')
    save(ROOT/names[3], plan, exclusive=False)
    index = json.loads(before[names[4]])
    index.update(entry_SHA256=plan['entry_SHA256'], mount_plan_SHA256=sha(ROOT/names[3]),
        actual_producer_route_preparation=str(ROOT/'0008-four-gpu-preparation-v4.json'))
    index['script_SHA256'] = {name:sha(ROOT/name) for name in index['script_SHA256']}
    save(ROOT/names[4], index, exclusive=False)
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), collector_SHA256=sha(collector),
        producer_entry_SHA256=producer['entry_SHA256'], source_reverse_equal=True,
        old_failed_collector_and_collection_preserved=True, original_semantic_and_factor_checks_unchanged=True,
        before_SHA256={name:hashlib.sha256(raw).hexdigest() for name,raw in before.items()},
        after_SHA256={name:sha(ROOT/name) for name in names},
        actual_Task_source_output_client_external_and_index25_still_required=True,
        formal_index_advanced=False, new_Task_created=False)
    save(ROOT/'0008-v4-collection-index-preparation.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
