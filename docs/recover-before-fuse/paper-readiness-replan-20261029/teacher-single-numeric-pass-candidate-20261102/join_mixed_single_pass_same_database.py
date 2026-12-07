"""Full46 mixed target/original-five report bridge; Linux, no numeric calls.

Execution, source-preserving transport and live-registration qualification remain
separate mandatory gates. This CLI never grants teacher or priority admission.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import traceback
import time

PINS = {
    'join_mixed_single_pass_reports.py': 'fb060c280b28b3c731da007abf46e29dbbbd399b03609d88bf2362abf3250daa',
    'mixed_single_pass_cohort_reader.py': '841db036be24bf95dcaafb7207e793eebd1e752fa47f1b54c32067a778f514e3',
    'single_pass_report_contract.py': '9f5b5c92a074c471a497f781bc3acfcceff8f0274ea22799d2b55f426ba5d491',
    'single_pass_five_scope_bridge.py': '1b3919fb7371ec42ccbc1a68f17987782a11ecb15ee37bd63e1e0be9d329bb86',
}
ORIGINAL = '7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
FIVE = '61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871'
METADATA = 'd6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed(path, expected):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    assert sha(path) == expected
    return path


def load(path, expected, name):
    path = fixed(path, expected)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_same_cohort(data, old_data, targets, five):
    strip = lambda d: {k:v for k,v in d.items() if k not in ('verification_source_chain', 'driver_pins')}
    assert strip(data) == strip(old_data), 'inputs/models/source rows differ'
    ids = [row['sequence_id'] for row in data['rows']]
    assert len(ids) == len(set(ids)) == 46
    for records in (targets, five):
        observed = [row['sequence_id'] for row in records]
        assert len(observed) == len(set(observed)) == 46 and set(observed) == set(ids)
    return sorted(ids)


def metadata_references(records, observation, read_ref):
    assert observation['kind']=='original_five_scope_database_current_file_metadata_only'
    seen={row['sequence']:row for row in observation['files']}
    assert len(seen)==len(observation['files'])==len(records)==46
    assert set(seen)=={row['sequence_id'] for row in records}
    expected={}
    for row in records:
        sid=row['sequence_id'];receipt=read_ref(row['receipt'])
        assert seen[sid]['receipt_reference']==row['receipt']
        source=receipt.get('original_database',receipt.get('database'))
        assert type(source) is dict and seen[sid]['original_database_reference']==source
        expected[sid]=source
    return expected


def main():
    ap = argparse.ArgumentParser()
    fields = ('manifest', 'source-lock', 'reader-sources', 'report-index', 'partition',
              'base-entry-root', 'report-root', 'legacy-checker', 'five-index',
              'original-helper-root', 'source-aware-five-reader', 'storage-metadata-reader',
              'database-metadata-before', 'output')
    for name in fields:
        ap.add_argument('--'+name, type=Path, required=True)
    for name in ('manifest', 'source-lock', 'reader-sources', 'report-index', 'partition', 'five-index',
                 'database-metadata-before'):
        ap.add_argument('--'+name+'-sha256', required=True)
    a = ap.parse_args()
    assert platform.system() == 'Linux' and not sys.flags.optimize
    began=time.time()
    here = Path(__file__).resolve().parent
    for name, pin in PINS.items():
        fixed(here/name, pin)
    original_path = fixed(a.original_helper_root/'join_original_six_scope_reports.py', ORIGINAL)
    fixed(a.original_helper_root/'run_original_five_scopes_once.py',
          '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377')
    fixed(a.original_helper_root/'run_remaining_five_scope_sequence_once.py',
          'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26')
    sys.path.insert(0, str(a.original_helper_root.absolute()))
    original = load(original_path, ORIGINAL, 'mixed_full46_original_six')
    five_reader = load(a.source_aware_five_reader, FIVE, 'mixed_full46_original_five')
    core = load(here/'mixed_single_pass_cohort_reader.py', PINS['mixed_single_pass_cohort_reader.py'], 'mixed_full46_core')
    protocol = load(here/'single_pass_report_contract.py', PINS['single_pass_report_contract.py'], 'mixed_full46_protocol')
    bridge = load(here/'single_pass_five_scope_bridge.py', PINS['single_pass_five_scope_bridge.py'], 'mixed_full46_bridge')
    metadata = load(a.storage_metadata_reader, METADATA, 'mixed_full46_original_metadata_transport')
    base, old_data, old_pins, reference, unused_old_transport = original.load_contract()
    pinned = {}
    for name in ('manifest', 'source_lock', 'reader_sources', 'report_index', 'partition', 'five_index',
                 'database_metadata_before'):
        path, digest = getattr(a, name), getattr(a, name+'_sha256')
        fixed(path, digest)
        pinned[str(path.absolute())] = digest
    data = json.loads(a.manifest.read_bytes())
    closure = json.loads(a.source_lock.read_bytes())
    records = json.loads(a.report_index.read_bytes())['reports']
    five_records = json.loads(a.five_index.read_bytes())['reports']
    ids = require_same_cohort(data, old_data, records, five_records)
    before=json.loads(a.database_metadata_before.read_bytes())
    observed=datetime.datetime.fromisoformat(before['at'])
    assert observed.tzinfo is not None and 0<=began-observed.timestamp()<=120
    expected_metadata=metadata_references(five_records,before,original.original.read_ref)
    out = a.output.absolute()
    assert not out.exists() and out.parent.is_dir()
    assert not any(p.is_symlink() for p in (out, *out.parents))
    out.mkdir()
    try:
        # Re-run the fixed full46 field CLI, including unchanged legacy30 source
        # checks in fresh children. A precomputed caller success flag is unused.
        command = [sys.executable, '-B', str(here/'join_mixed_single_pass_reports.py')]
        for name in ('manifest', 'source-lock', 'reader-sources', 'report-index', 'partition',
                     'base-entry-root', 'report-root', 'legacy-checker'):
            command += ['--'+name, str(getattr(a, name.replace('-', '_')))]
        for name in ('manifest', 'source-lock', 'reader-sources', 'report-index', 'partition'):
            command += ['--'+name+'-sha256', getattr(a, name.replace('-', '_')+'_sha256')]
        command += ['--output', str(out/'target-fields')]
        child = subprocess.run(command, capture_output=True, text=True)
        (out/'target-fields-process.json').write_text(json.dumps(dict(
            exit_code=child.returncode, stdout=child.stdout, stderr=child.stderr, automatic_retry=False), indent=2))
        assert child.returncode == 0, child.stderr
        target_proof = out/'target-fields/cohort-fields-join.json'
        coverage = json.loads(target_proof.read_bytes())['coverage']
        assert coverage['sequences'] == 46 and coverage['events'] == 7445
        assert coverage['labels'] == 5560061 and coverage['factor_rows'] == 223355
        by_id = {r['sequence_id']:r for r in records}
        five_by_id = {r['sequence_id']:r for r in five_records}
        joined = []
        with metadata.installed(original,before,expected_metadata) as metadata_counts:
            for sid in ids:
                record = by_id[sid]
                report = json.loads(core.read_artifact(record, a.report_root))
                context = original.sequence_context(base, old_data, reference, sid)
                if record['protocol'] == 'single_numeric_pass_v1':
                    checked = bridge.join_new_target(report, record, context, reference, five_by_id[sid],
                        original, five_reader.five_report_values, core, data, a.manifest_sha256,
                        closure, a.source_lock_sha256, a.report_root, protocol)
                else:
                    receipt, values, refs, source_protocol = five_reader.five_report_values(five_by_id[sid], context, original)
                    original.cross_scope(report, values, context, reference)
                    checked = dict(sequence_id=sid, database_sha256=report['database_sha256'],
                        source_task=report['source_task'], events=report['events'], labels=report['numeric']['labels'],
                        factor_rows=report['original_factors']['rows'], original_five_reports=refs,
                        five_evidence_source_protocol=source_protocol)
                joined.append(checked)
        assert metadata_counts['original_database_payload_reads']==0
        assert metadata_counts['original_database_stat_calls']>=90
        assert {name:sum(row[name] for row in joined) for name in ('events','labels','factor_rows')} == {
            'events':7445, 'labels':5560061, 'factor_rows':223355}
        for path, pin in pinned.items():
            fixed(path, pin)
        for name, pin in PINS.items():
            fixed(here/name, pin)
        fixed(original_path, ORIGINAL)
        fixed(a.source_aware_five_reader, FIVE)
        fixed(a.storage_metadata_reader, METADATA)
        result = dict(kind='mixed_teacher_full46_original_five_same_database_fields_join_v1',
            at=datetime.datetime.now().astimezone().isoformat(), entry_SHA256=sha(__file__),
            input_pins=pinned, target_field_proof=dict(path=str(target_proof), sha256=sha(target_proof)),
            metadata_transport_source_SHA256=METADATA,original_metadata_predicate_counts=metadata_counts,
            database_metadata_before_SHA256=a.database_metadata_before_sha256,
            report_started_epoch=began,report_finished_epoch=time.time(),
            original_storage_metadata_finalization_required=True,
            fresh_before_after_original_storage_stability_checked=False,
            database_payloads_provided_by_this_transport=False,database_payload_SHA_rechecked=False,
            sequences=joined, coverage=coverage, original_five_source_aware_reader_retained=True,
            original_legacy30_checks_executed_in_fresh_children=True,
            all46_target_and_original_five_same_database_fields_joined=True,
            task_execution_and_terminal_transport_still_required=True,
            numerical_oracles_reexecuted=False, report_headers_rewritten=False,
            full_teacher_scientific_acceptance=False, priority_training_admitted=False,
            formal_resource_comparison=False, full_A_K_complete=False)
        (out/'same-database-full46-fields.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(dict(sequences=46, full_teacher_scientific_acceptance=False,
                              task_execution_and_terminal_transport_still_required=True)))
    except BaseException:
        with (out/'failure.json').open('x') as handle:
            json.dump(dict(traceback=traceback.format_exc(), automatic_retry=False,
                           partial_outputs_preserved=True), handle)
        raise


if __name__ == '__main__':
    main()
