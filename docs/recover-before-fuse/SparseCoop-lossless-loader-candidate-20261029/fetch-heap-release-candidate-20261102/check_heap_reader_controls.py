"""Synthetic software fixtures only. Never publish them as a pipeline result."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile

from heap_evidence_contract import TORCH_SOURCES
from validate_heap_worker_evidence import validate_gc_evidence


def dump(value):
    return json.dumps(value, separators=(',', ':')).encode()


def main():
    root = Path(__file__).absolute().parent
    archive = root / 'reference-GC24-archive.tar.gz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == '857ece58d391d168e0a7854ed44bd2dac65a56e2860fa38c6a60015fec99a44d'
    reference = {}
    with tarfile.open(archive) as stream:
        for member in stream:
            path = Path(member.name)
            assert not path.is_absolute() and '..' not in path.parts
            if member.isdir():
                continue
            assert member.isfile()
            parts = path.parts
            if parts and parts[0] in ['gc-control-output', 'boundary-output']:
                parts = parts[1:]
            name = str(Path(*parts))
            assert name not in reference
            reference[name] = stream.extractfile(member).read()
            assert len(reference[name]) == member.size
    assert len(reference) == 825
    old_source = root / 'reference-validate_gc_worker_evidence.py'
    assert hashlib.sha256(old_source.read_bytes()).hexdigest() == 'db60fc0cdecf3afdd4ce674405ba902dad70248dcf71b7f88b341d3c7931f519'
    spec = importlib.util.spec_from_file_location('unchanged_reference_GC24_reader', old_source)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    oldpins = json.loads((root / 'reference-source-pins.json').read_bytes())
    raw = json.loads(reference['gc-worker-pipeline-result.json'])
    assert old.validate_gc_evidence(raw, reference, oldpins)['unique_compared_batches'] == 64
    pins = json.loads((root / 'heap-control-source-pins.json').read_bytes())
    result = copy.deepcopy(raw)
    files = dict(reference)
    result['executed_source_sha256'] = {n: r['sha256'] for n, r in pins['sources'].items()}
    result['entry_sha256'] = pins['sources']['run_gc_fork_pipeline_control.py']['sha256']
    gate = dict(Torch_version='1.13.0+cu116', source_pins=TORCH_SOURCES,
                worker_info_before_initializer=True, initializer_before_factory=True,
                numerical_or_pipeline_qualified=False)
    result['heap_Torch_source_gate_before'] = copy.deepcopy(gate)
    result['heap_Torch_source_gate_after'] = copy.deepcopy(gate)
    for name in pins['sources']:
        files['_executed_sources/' + name] = (root / name).read_bytes()
    install_names = []
    fetch_names = []
    for group in result['initializer_policy_records']['candidate']:
        side, rank = group['side'], group['rank']
        prefix = 'candidate/%s/sampler-rank-%d/' % (side, rank)
        for worker in group['records']:
            wid = worker['worker_id']
            install = dict(kind='child_original_fetch_then_glibc_trim_unqualified_v1',
                           rank=rank, worker_id=wid, workers=24, pid=worker['pid'],
                           parent_pid=worker['parent_pid'], original_factory_forwarding_enabled=True,
                           parent_patch=False, model_or_full_pipeline_qualified=False,
                           model_or_optimizer_modified=False, original_initializer_completed_once=True,
                           original_initializer_RNG=worker['after_original_initializer_rng_sha256'],
                           after_heap_installation_RNG=worker['after_original_initializer_rng_sha256'],
                           heap_source_SHA256=pins['sources']['heap_gc_native_loader.py']['sha256'],
                           fetch_source_SHA256=pins['sources']['fetch_heap_release.py']['sha256'],
                           Torch_version='1.13.0+cu116')
            name = prefix + 'heap-install-rank-%d-id-%d.json' % (rank, wid)
            files[name] = dump(install)
            install_names.append(name)
            memory = copy.deepcopy(worker['own_memory']['PSS_USS_own_process'])
            fetch = dict(kind='original_fetch_completed_then_heap_release_v1', fetch_calls=1,
                         trim_result=0, rank=rank, worker_id=wid, pid=worker['pid'],
                         parent_pid=worker['parent_pid'], output_object_not_changed=True,
                         memory_benefit_not_inferred=True, memory=dict(before=memory, after=memory))
            name = prefix + 'heap-fetch-rank-%d-id-%d.jsonl' % (rank, wid)
            files[name] = dump(fetch) + b'\n'
            fetch_names.append(name)
    assert len(install_names) == len(fetch_names) == 384

    def check(r, f):
        f = dict(f)
        f['gc-worker-pipeline-result.json'] = dump(r)
        return validate_gc_evidence(r, f, pins)

    checks = ['unchanged original reader verifies real old64 reference evidence']
    positive = check(result, files)
    assert positive['unique_compared_batches'] == 64 and positive['complete_output_files'] == 1596
    checks.append('synthetic full384-install384-fetch fixture accepted, not real pipeline evidence')
    required = set()
    for group in result['initializer_policy_records']['candidate']:
        side, rank = group['side'], group['rank']
        prefix = 'candidate/%s/sampler-rank-%d/' % (side, rank)
        trace = [json.loads(x) for x in files[prefix + 'transport-rank-%d.jsonl' % rank].splitlines()]
        for row in trace[2:]:
            required.add(prefix + 'heap-fetch-rank-%d-id-%d.jsonl' % (rank, row['worker_id']))
    partial = {n: b for n, b in files.items() if n not in fetch_names or n in required}
    assert check(result, partial)['unique_compared_batches'] == 64
    checks.append('undelivered fetches need not be claimed; every delivered worker still bound')

    def reject(label, mutate):
        r, f = copy.deepcopy(result), dict(files)
        mutate(r, f)
        try:
            check(r, f)
        except (AssertionError, KeyError, ValueError):
            checks.append(label)
        else:
            raise AssertionError('invalid fixture accepted: ' + label)

    def change_json(f, name, key, value):
        row = json.loads(f[name])
        row[key] = value
        f[name] = dump(row)

    reject('reject missing mandatory install', lambda r, f: f.pop(install_names[0]))
    reject('reject missing delivered-worker fetch', lambda r, f: f.pop(sorted(required)[0]))
    reject('reject unexpected unbound file', lambda r, f: f.update({'extra.json': b'{}'}))
    reject('reject changed executed source', lambda r, f: f.update({'_executed_sources/fetch_heap_release.py': b'changed'}))
    reject('reject runtime source substitution', lambda r, f: r['heap_Torch_source_gate_before'].update(Torch_version='1.9.1+cu111'))
    reject('reject changed runtime source after control', lambda r, f: r['heap_Torch_source_gate_after']['source_pins'].update({'worker.py': '0' * 64}))
    for key, value in [('parent_pid', -1), ('pid', -1), ('worker_id', 99),
                       ('original_initializer_completed_once', False),
                       ('original_factory_forwarding_enabled', False),
                       ('after_heap_installation_RNG', '0' * 64),
                       ('fetch_source_SHA256', '0' * 64), ('heap_source_SHA256', '0' * 64),
                       ('model_or_optimizer_modified', True)]:
        reject('reject install mutation ' + key, lambda r, f, k=key, v=value: change_json(f, install_names[0], k, v))
    for key, value in [('trim_result', True), ('trim_result', 2), ('fetch_calls', 2),
                       ('worker_id', 99), ('parent_pid', -1), ('output_object_not_changed', False),
                       ('memory_benefit_not_inferred', False)]:
        reject('reject fetch mutation ' + key + str(value), lambda r, f, k=key, v=value: change_json(f, fetch_names[0], k, v))
    reject('reject duplicate JSON field', lambda r, f: f.update({install_names[0]: f[install_names[0]][:-1] + b',"rank":999}'}))
    reject('reject wrong declared coverage', lambda r, f: r['coverage'].update(unique_compared_batches=63))

    def change_original_batch(r, f):
        row = r['records']['candidate'][0]
        row['complete_batch_sha256'] = '0' * 64
        prefix = 'candidate/%s/sampler-rank-%d/' % (row['side'], row['rank'])
        path = prefix + 'transport-rank-%d.jsonl' % row['rank']
        trace = [json.loads(x) for x in f[path].splitlines()]
        trace[row['batch'] + 2]['complete_batch_sha256'] = '0' * 64
        f[path] = b'\n'.join(dump(x) for x in trace) + b'\n'
    reject('original cross-arm full batch byte comparison still rejects mismatch', change_original_batch)

    def change_original_worker_rng(r, f):
        group = r['initializer_policy_records']['candidate'][0]
        worker = group['records'][0]
        worker['after_original_initializer_rng_sha256'] = '0' * 64
        rank, wid = group['rank'], worker['worker_id']
        prefix = 'candidate/%s/sampler-rank-%d/' % (group['side'], rank)
        f[prefix + 'gc-worker-rank-%d-id-%d.json' % (rank, wid)] = dump(worker)
        name = prefix + 'heap-install-rank-%d-id-%d.json' % (rank, wid)
        row = json.loads(f[name])
        row['original_initializer_RNG'] = row['after_heap_installation_RNG'] = '0' * 64
        f[name] = dump(row)
    reject('original cross-arm worker RNG comparison still rejects mismatch', change_original_worker_rng)
    summary = dict(kind='synthetic_heap_reader_software_controls_not_scientific_acceptance',
                   checks=checks, control_count=len(checks), original_reference_files=825,
                   synthetic_install_groups=384, source_files=11, fixture_saved_as_runtime_result=False,
                   actual_new_Linux_pipeline_executed=False, model_executed=False,
                   memory_benefit_proven=False, native_eight_rank_qualified=False,
                   reader_SHA256=hashlib.sha256((root / 'validate_heap_worker_evidence.py').read_bytes()).hexdigest(),
                   contract_SHA256=hashlib.sha256((root / 'heap_evidence_contract.py').read_bytes()).hexdigest())
    (root / 'heap-reader-software-controls.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
