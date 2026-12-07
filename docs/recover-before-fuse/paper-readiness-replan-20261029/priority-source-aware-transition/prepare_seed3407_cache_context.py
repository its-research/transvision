"""Bind original cache/model prerequisites without recomputing a teacher row.

Run only the original CacheAdmission constructor and stat the named cache
members. Full raw-member SHA validation remains mandatory when staging/reading
the inputs for a separately authorized numerical supplement.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
FROZEN = BASE / 'source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004'
CHECKPOINT = BASE / 'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed3407/checkpoint'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def ordinary(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), path
    return path


def ref(path):
    path = ordinary(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def read_ref(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    assert json.loads(path.read_bytes()) == value


def main():
    out = HERE / 'seed3407-original-cache-context-preparation-20261029'
    assert not out.exists()
    scope_ref = ref(HERE / 'remaining-original-teacher-scopes-20261029.json')
    assert scope_ref['sha256'] == 'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7'
    scope = read_ref(scope_ref)
    request = scope['complete_supplement_request']
    freeze_ref = ref(FROZEN / 'source-freeze.json')
    frozen = read_ref(freeze_ref)
    sources = {}
    for name in ('final_cache203.py', 'rbf_final_refit_forest_binding.py', 'rbf_nested_seen_val_v2_common.py'):
        r = ref(FROZEN / name)
        assert r['sha256'] == frozen['sources'][name]
        sources[name] = r
    assert sources['final_cache203.py'] == request['oracles']['runtime_raw_cache203_context']
    checkpoint_ref = ref(CHECKPOINT)
    assert checkpoint_ref['sha256'] == request['checkpoint_sha256']
    out.mkdir()
    reads, active = set(), [False]
    def record_read(event, args):
        if active[0] and event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).absolute()
            if path.is_relative_to(BASE) and path.is_file():
                reads.add(path)
    sys.addaudithook(record_read)
    start = datetime.datetime.now().astimezone()
    wall, cpu = time.monotonic(), time.process_time()
    try:
        assert 'torch' not in sys.modules
        sys.path.insert(0, str(FROZEN))
        spec = importlib.util.spec_from_file_location('five_scope_original_final_cache', FROZEN / 'final_cache203.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        active[0] = True
        try:
            admission = module.CacheAdmission(3407, CHECKPOINT)
        finally:
            active[0] = False
        assert 'torch' not in sys.modules
        assert admission.binding['final_model_sha256'] == request['final_model_sha256']
        assert admission.binding['checkpoint_sha256'] == request['checkpoint_sha256']
        assert admission.binding['cache_manifest_sha256'] == request['cache_manifest_sha256']
        assert admission.binding['rows'] == 223355
        assert sum(map(len, admission.events.values())) == 7445 and len(admission.events) == 46
        assert set(admission.events) == {r['sequence_id'] for r in request['sequences']}
        for row in request['sequences']:
            assert len(admission.events[row['sequence_id']]) == row['expected_events']
        assert len(admission.frames) == 16338
        members, unavailable = {}, []
        for record in admission.frames.values():
            for role in ('metadata', 'arrays'):
                item = record['manifest_entry'][role]
                relative = Path(item['path'])
                assert not relative.is_absolute() and '..' not in relative.parts
                target = admission.root / relative
                target_ref = dict(path=str(target), bytes=item['bytes'], sha256=item['sha256'], role=role)
                if str(target) in members:
                    assert members[str(target)] == target_ref
                members[str(target)] = target_ref
                if not target.is_file() or target.is_symlink() or target.stat().st_size != item['bytes']:
                    unavailable.append(target_ref)
        manifest_ref = ref(admission.root / 'manifest.json')
        assert manifest_ref['sha256'] == request['cache_manifest_sha256']
        inputs = dict(kind='seed3407_original_cache_member_inventory_for_teacher_supplement',
            cache_root=str(admission.root), cache_manifest=manifest_ref,
            raw_member_count=len(members), raw_member_bytes=sum(r['bytes'] for r in members.values()),
            members=list(sorted(members.values(), key=lambda r:r['path'])),
            all_member_names_and_sizes_present=not unavailable, unavailable=unavailable,
            full_raw_member_SHA_reread_this_preparation=False,
            full_SHA_required_when_staged_and_consumed=True)
        member_path = out / 'original-cache-member-inventory.json'
        save(member_path, inputs)
        constructor_reads = [ref(path) for path in sorted(reads)]
        assert checkpoint_ref in constructor_reads
        assert ref(CHECKPOINT) == checkpoint_ref
        for r in sources.values():
            assert ref(r['path']) == r
        report = dict(kind='original_seed3407_cache_constructor_only_binding_preparation_v1',
            at=datetime.datetime.now().astimezone().isoformat(), started=start.isoformat(),
            wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu,
            source_scope=scope_ref, original_source_freeze=freeze_ref, sources=sources,
            checkpoint=checkpoint_ref, entry=ref(__file__), cache_constructor_binding=admission.binding,
            constructor_read_files=constructor_reads, cache_member_inventory=ref(member_path),
            events=7445, sequences=46, frames=16338, model_rows=223355,
            seed3407_original_constructor_passed=True, all_named_raw_members_and_sizes_present=not unavailable,
            real_frame_feature_recomputation_executed=False, real_database_oracles_executed=False,
            model_or_optimizer_executed=False, original_numeric_acceptance_repeated=False,
            original_numeric_acceptance_references_retained=True, sources_or_tasks_modified=False,
            full_teacher_admitted=False, priority_training_admitted=False,
            execution_authorized_by_this_record=False,
            remaining=['Full member SHA readback in the actual staging/execution environment.',
                       'Source-bound five-scope runtime qualification and original numerical checks.',
                       'Join all required per-sequence scopes before the priority consumer gate.'])
        path = out / 'constructor-only-binding.json'
        save(path, report)
        print(json.dumps(dict(report=ref(path), constructor_reads=len(constructor_reads),
            cache_members=len(members), cache_member_bytes=inputs['raw_member_bytes'],
            unavailable=len(unavailable), real_numerical_execution=False,
            wall_seconds=report['wall_seconds'], CPU_seconds=report['CPU_seconds'])))
    except BaseException as error:
        save(out / 'preparation-failure.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
            error=type(error).__name__, message=str(error), real_numerical_experiment_executed=False,
            outputs_preserved=True))
        raise


if __name__ == '__main__':
    main()
