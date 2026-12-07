"""Stage only already completed evidence and unchanged groups for local checks.

No publication, remote execution, numerical recomputation or training. Large
database/raw-cache contents are not copied; their original receipts are kept.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PREFIX = BASE/'local-workspace/transvision/docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-evidence', type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('portable_evidence_reader', HERE/'portable_evidence_reader.py')
    reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
    out = reader.ordinary(args.output)
    reader.require(out.is_relative_to(BASE) and not out.exists() and out.parent.is_dir(), 'new external directory required')
    reader.require(digest(args.input_evidence) == args.input_sha256, 'input evidence SHA')
    data = reader.decode(args.input_evidence.read_bytes())
    reader.require(data['kind'] == 'mixed_teacher_preserved_groups_six_scope_evidence_prerequisite_v2', 'input kind')
    out.mkdir(); (out/'files').mkdir()
    started = time.monotonic()
    files, roots = {}, {}

    def add(record):
        if not isinstance(record, dict):
            record = {'path':str(record)}
        source = reader.ordinary(record['path'])
        reader.require(source.is_file() and source.is_relative_to(BASE), 'ordinary external source required')
        size = source.stat().st_size
        reader.require(size <= 16*1024**2, 'evidence file exceeds 16 MiB: '+str(source))
        raw = source.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
        reader.require(len(raw) == size, 'source changed while reading')
        reader.require(record.get('sha256', sha) == sha and record.get('bytes', size) == size, 'source ref differs: '+str(source))
        ref = dict(path=str(source), bytes=size, sha256=sha)
        if str(source) in files:
            existing = files[str(source)]
            reader.require(existing['bytes'] == size and existing['sha256'] == sha, 'source changed during packaging')
            return ref
        rel = 'files/'+str(len(files)).zfill(4)+'-'+sha
        with (out/rel).open('xb') as stream:
            stream.write(raw)
        reader.require(digest(out/rel) == sha and (out/rel).stat().st_size == size, 'copy full readback')
        files[str(source)] = dict(source_path=str(source), relative_path=rel, bytes=size, sha256=sha)
        return ref

    def load(record):
        ref = add(record)
        return reader.decode((out/files[ref['path']]['relative_path']).read_bytes())

    def root(name, path):
        roots[name] = add(path)
        if name in reader.PINS:
            reader.require(roots[name]['sha256'] == reader.PINS[name], 'frozen root SHA: '+name)
        return load(roots[name]) if Path(roots[name]['path']).suffix == '.json' else None

    root('input_evidence', dict(path=str(args.input_evidence), sha256=args.input_sha256))
    for key, name in [('mixed_predicates','join_mixed_priority_evidence_v2.py'),
        ('six_predicates','join_original_six_scope_reports.py'), ('five_predicates','run_remaining_five_scope_sequence_once.py'),
        ('original_five','run_original_five_scopes_once.py')]:
        root(key, HERE/name)
    pins = root('source_pins', HERE/'source-pins.json')
    manifest = load(pins['inputs']['manifest'])
    roles = load(data['actual_source_roles']); audit = load(data['original_consumer_audit'])
    for task, records in roles['actual_runtime_source_files'].items():
        for record in records.values():
            add(record)
    for record in roles['exact_shared_feature_modules']:
        add(record)
    add(audit['frozen_trainer'])
    for key in ('main','byte'):
        add(audit['reusable_main_lineage'][key])
    add(data['main_prerequisite'])
    lineage = root('lineage', HERE/'original-numeric-lineage-20261029.json')
    for record in [*lineage['sources'].values(), *lineage['original_five_scopes'].values()]:
        add(record)
    proof = load(data['six_scope_evidence'])
    scope = root('scope_request', HERE/'remaining-original-teacher-scopes-20261029.json')
    schema = root('schema', HERE/'five-scope-compatibility-preparation-20261029/compatibility-report.json')
    cache = root('cache', HERE/'seed3407-original-cache-context-preparation-20261029/constructor-only-binding.json')
    for record in [*scope['complete_supplement_request']['oracles'].values(), schema['versioned_structure'], *cache['sources'].values(), cache['cache_member_inventory']]:
        add(record)
    root('independent_root_tree', BASE/'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py')
    for prefix, dirname in [('restored','restored112-numeric-storage-preparation'), ('a100','a100-full46-payload-cache-preparation-20261028')]:
        root(prefix+'_manifest', PREFIX/dirname/'entry/candidate-input-manifest.json')
        root(prefix+'_driver', PREFIX/dirname/'entry/run_mixed_teacher_numeric.py')
    root('target_join', PREFIX/'a100-full46-payload-cache-preparation-20261028/entry/join_mixed_teacher_numeric.py')
    factor_rows = None
    for row in data['sequences']:
        record = row['actual_target_record']
        target = load(record)
        reference = target['original_factors']['reference_binding']['per_sequence_rows']
        reader.require(factor_rows is None or factor_rows == reference, 'factor scope differs')
        factor_rows = reference
        proof_ref = dict(path=record['collection_receipt_path'], sha256=record['collection_receipt_sha256'])
        transport = load(proof_ref)
        if record['protocol'] == 'restored112_payload_cache':
            add(Path(proof_ref['path']).parent/'all-output-SHA-readback.json')
        else:
            reader.require(record['protocol'] == 'a100_payload_cache', 'unknown verifier')
            add(dict(path=transport['submission_path'], sha256=transport['submission_sha256']))
            add(transport['downloaded_artifacts']['execution-'+row['sequence_id']])
        receipt = load(row['five_scope_receipt']); completed = load(receipt['completion'])
        for record in [receipt['entry'], receipt['collector'], receipt['process_exit']]:
            add(record)
        terminal = load(receipt['process_exit'])
        add(terminal['stdout'])
        for record in receipt['complete_attempt_files']:
            if record != completed['database']:
                add(record)
        add(row['serialization_receipt']); add(row['groups'])
    catalog = dict(kind=reader.KIND, roots=roots, files=list(files.values()), expected_factor_rows=factor_rows,
        original_reports_rewritten=False, large_original_database_and_cache_files_copied=False,
        publication_authorized_by_catalog=False, model_execution_authorized_by_catalog=False)
    with (out/'catalog.json').open('x') as stream:
        json.dump(catalog, stream, indent=2, allow_nan=False); stream.write('\n')
    catalog_sha = digest(out/'catalog.json')
    evidence = reader.Evidence(out, catalog_sha)
    for record in files.values():
        evidence.raw(evidence.ref(record['source_path']))
    report = dict(kind='teacher3407_portable_evidence_local_staging_v1', at=datetime.datetime.now().astimezone().isoformat(),
        catalog=dict(path=str(out/'catalog.json'), bytes=(out/'catalog.json').stat().st_size, sha256=catalog_sha),
        file_count=len(files), file_bytes=sum(r['bytes'] for r in files.values()),
        original_source_and_destination_full_SHA_verified=True, no_raw_report_bytes_rewritten=True,
        database_or_raw_cache_payload_copied=False, scientific_acceptance=False, priority_training_admitted=False,
        remote_transfers=0, model_or_numerical_oracle_executions=0, wall_seconds=time.monotonic()-started)
    with (out/'local-staging-readback.json').open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
