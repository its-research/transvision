"""Read the ten final production resumes and their CI source evidence from ClearML.

Only code packages, registered receipts and text journals are read. The Linux
archive-verification receipts supply the SQLite and prediction identities.
"""
import ast
import io
import json
import os
import tarfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request

from verify_resumed_runtime_sources import (
    CACHED, FILES, FILES_NETLOCS, FROZEN, MODULES, PLAN, PREVIOUS, ROOT,
    Registry, digest, encoded, identity, literal, load_runtime, metadata_for, pinned,
)
from collect_verified_coverage import BATCHES
from handoff_independent_units81 import CORRECTED_41_ARCHIVE


A = 'f52c6ced44f34150b40cbcf46d021a87'
B = 'f1030b9bf0874e98ad14ce3f82ae5315'
T14 = '7ae279c63b1f40439795dc143c65db74'
T41 = 'ddca99cf430f41809f79b65fcb761f11'
READBACK = '67175ab3dbe149a59d77606a8b710e8e'
SOURCE_HASHES = {
    A: '0d521dcf232a038489a50d9d9228dd73174f3f011c55a39b35fd3e88fa3ff485',
    B: '1de141ac427f1e48c5837a5c4e1a67d49acc45c474959ff30f5ba6e8f0ec8a4f',
    T14: 'a7579ca0808994b7c15af50b19891b2dff67625fb9c769cabea3d654e7b476dd',
    T41: 'e9df192243d4c6865d6234ea30b4855098b9860069ee1f4b23b84c82ba7489b5',
}
RESUMES = {
    5: (A, 273, 'event272-log', 'remaining-terminal'),
    14: (T14, 273, 'production-log', 'remaining-terminal'),
    23: (A, 274, 'event273-log', 'remaining-terminal'),
    32: (A, 276, 'event275-log', 'remaining-terminal'),
    41: (T41, 276, 'resume-log', 'resume-from275-dispatch'),
    50: (B, 277, 'slot-log', 'slot-terminal'),
    53: (B, 69, 'resume-log', 'resume-slot-terminal'),
    59: (B, 286, 'slot-log', 'slot-terminal'),
    68: (B, 286, 'slot-log', 'slot-terminal'),
    77: (A, 296, 'event296-log', 'remaining-terminal'),
}


def pin(blob):
    return dict(bytes=len(blob), sha256=digest(blob))


def checked_members(registry, task, key, prefix, manifest_name, *, declaration=None):
    meta = metadata_for(registry.task(task), key)
    reg = identity(task, meta)
    if declaration is not None:
        assert all(reg[k] == v for k, v in declaration.items())
    if key == 'unit14-2080ti-repair-package':
        assert (reg['bytes'], reg['sha256']) == (
            3383545, '1ecdc277648d3769316a35baf9b08749cb1909dae863daa4469ff8a771a04d2e')
        src = urlsplit(meta['uri'])
        assert src.scheme == 'http' and src.netloc in FILES_NETLOCS and not src.query and not src.fragment
        url = urlunsplit(('http', urlsplit(FILES).netloc, src.path, '', ''))
        req = Request(url, headers={'Authorization': registry.client.authorization, 'Accept-Encoding': 'identity'})
        with registry.client.opener.open(req, timeout=30) as response:
            blob = response.read(reg['bytes'] + 1)
    else:
        blob = registry.client.read_artifact(meta)
    assert pin(blob) == {k: reg[k] for k in ('bytes', 'sha256')}
    with tarfile.open(fileobj=io.BytesIO(blob)) as package:
        files = {}
        for m in package:
            if m.isdir():
                continue
            assert m.isfile() and m.name not in files and m.size <= 12_000_000
            files[m.name] = package.extractfile(m).read()
            assert len(files[m.name]) == m.size
    if not manifest_name:
        return reg, files, {}
    manifest = json.loads(files[manifest_name])['sources']
    assert len(manifest) == 151
    assert all(pin(files[prefix + n]) == declared for n, declared in manifest.items())
    return reg, files, manifest


def journal(registry, producer, unit, first, log_key, plan):
    raw, ref = registry.receipt(producer, f'unit{unit}-{log_key}')
    records = []
    for line in raw.splitlines():
        if line.startswith(b'{') and line.endswith(b'}'):
            obj = json.loads(line)
            if 'ordinal' in obj:
                records.append(obj)
            elif 'resumed_events' in obj:
                assert obj['events'] == plan['events'] and obj['resumed_events'] == plan['events'] - first
                assert obj['factor_rows'] == plan['expected_original_factor_rows']
                assert obj['state_replay_upper_bound'] == 65536
    assert [r['ordinal'] for r in records] == list(range(first, plan['events']))
    for r in records:
        assert r['event_id'] == f"nominal-10hz:{plan['sequence_id']}:{r['ordinal']:06d}"
        assert 0 <= r['state_updates'] <= 65536
    return dict(first=first, last=plan['events'] - 1, events=len(records), log=ref,
                maximum_charged_state_updates=max(r['state_updates'] for r in records))


def unit_runtime(registry, u, producer, tree, terminal, baseline):
    slot = literal(tree, 'SLOTS')[u] if u != 14 else {}
    source_manifest = 'candidate/runtime-manifest.json'
    prefix = 'candidate/runtime/'
    tid, key, expected = producer, '', None
    if u in (5, 23, 32):
        key = f'unit{u}-combined-resume-inputs'
        source_manifest = 'candidate/runtime-overlay-manifest.json'
        expected = dict(sha256=terminal['input_package_sha256'])
    elif u in (50, 59, 68):
        key = f'unit{u}-resume-inputs'
        source_manifest = 'candidate/runtime-overlay-manifest.json'
        prefix = 'candidate/runtime-overlay/'
        assert terminal['runner_sha256'] == slot['runner_sha256']
        wrapper = literal(tree, 'SLOT_WORKERS')[u]
        assert digest(wrapper.encode()) == terminal['slot_worker_sha256'] == slot['slot_worker_sha256']
        wrapper_tree = ast.parse(wrapper)
        expected = literal(wrapper_tree, 'RESUME_INPUT')
    elif u == 14:
        tid, key = literal(tree, 'INPUT'), 'unit14-2080ti-repair-package'
        expected = literal(tree, 'PACKAGE')
    elif u == 41:
        spec = slot['package']
        tid, key, expected = spec['task'], spec['key'], spec
        prefix, source_manifest = 'candidate41/runtime/', 'candidate41/runtime-manifest.json'
    elif u == 77:
        tid, key = terminal['candidate_task'], 'unit77-from295-candidate'
        assert tid in ast.unparse(tree)
    else:
        assert u == 53
        spec = slot['package']
        reg, files, _ = checked_members(registry, spec['task'], spec['key'], '', '', declaration=spec)
        launch = files['candidate53/launch-binding.json']
        declaration = json.loads(launch)
        assert digest(launch) == terminal['input_binding_sha256']
        assert declaration['runtime_manifest_sha256'] == CACHED
        assert declaration['slot_runner_sha256'] == slot['runner_sha256'] == digest(files['candidate53/resume_verified_slot.py'])
        assert declaration['resume_ordinals'] == [RESUMES[u][1], 374] and declaration['checkpoint'] == terminal['checkpoint']
        base = declaration['inputs']['base']
        assert identity(base['task'], metadata_for(registry.task(base['task']), base['key'])) == base
        files, _, _ = load_runtime(registry, 35, baseline)
        manifest = json.loads(files['candidate/runtime-overlay-manifest.json'])['sources']
        return reg, CACHED, manifest, dict(shared_source_package=base, runner_sha256=slot['runner_sha256'])
    reg, files, manifest = checked_members(registry, tid, key, prefix, source_manifest, declaration=expected)
    runner = {}
    if u in (5, 23, 32):
        info = json.loads(files[source_manifest])
        assert digest(files[source_manifest]) == terminal['runtime_overlay_manifest_sha256']
        assert info['production_entry']['sha256'] == terminal['runner_sha256'] == digest(files['candidate/four-slot-remaining.py'])
        runner['runner_sha256'] = terminal['runner_sha256']
    elif u in (50, 59, 68):
        link = json.loads(files['candidate/verified-continuation-source.json'])
        assert (link['unit'], link['first_remaining_ordinal'], link['last_remaining_ordinal']) == (u, RESUMES[u][1], 309)
        checkpoint = metadata_for(registry.task(link['diagnostic_task']), f'unit{u}-diagnostic-copy.sqlite')
        assert link['checkpoint'] == dict(bytes=checkpoint['content_size'], sha256=checkpoint['hash'])
        executable = files[f'candidate/resume_unit{u}.py']
        assert pin(executable) == literal(wrapper_tree, 'RUNNER') and digest(executable) == slot['runner_sha256']
        runner['runner_sha256'] = digest(executable)
        runner['checkpoint'] = identity(link['diagnostic_task'], checkpoint)
    elif u == 14:
        body, actual_ref = registry.receipt(producer, 'actual-production-runtime-manifest')
        assert files['actual-production-runtime-manifest.json'] == body
        actual = json.loads(body)
        assert actual['sources'] == manifest
        assert all(pin(files[n]) == h for n, h in actual['additional_files'].items())
        runner.update(runner_sha256=digest(files['resume_gpu14.py']), production_runtime_receipt=actual_ref)
    elif u == 41:
        actual, readback = registry.receipt(producer, 'unit41-actual-resume-runtime-manifest')
        assert digest(actual) == terminal['actual_runtime_manifest_sha256']
        assert digest(files[source_manifest]) == terminal['original_runtime_manifest_sha256']
        for name, change in literal(tree, 'FROZEN_MAP_MODULES').items():
            assert manifest[name]['sha256'] == change['old_sha256']
            assert digest(change['source'].encode()) == change['new_sha256']
            manifest[name] = pin(change['source'].encode())
        assert manifest == json.loads(actual)['sources']
        runner.update(runner_sha256=terminal['code']['resume_corrected275.py'], production_runtime_receipt=readback)
        return reg, readback['sha256'], manifest, runner
    elif u == 77:
        assert digest(files['candidate/resume_unit77_from295.py']) == terminal['runner_sha256']
        runner['runner_sha256'] = terminal['runner_sha256']
    return reg, digest(files[source_manifest]), manifest, runner


def main():
    if not __debug__:
        raise RuntimeError('Source and receipt assertions must be enabled')
    plans = {r['unit']: r for r in pinned(ROOT / 'validation-plan.json', PLAN)['units']}
    baseline = pinned(FROZEN / 'actual-runtime-manifest.json', PREVIOUS)['sources']
    historic = pinned(ROOT / 'historical-resumed-ci-routes.json',
                      '5c5e484f3b494db7197bc7d5fb1cabb843d98dc6ad4b98c7b4ab7fa27b887fab')
    forest = MODULES + 'persistent_forest.py'
    forest_versions = historic['changed_sources'][forest]
    registry = Registry()
    result = []
    specs = {}
    for tid, (ids, expected) in BATCHES.items():
        src = registry.task(tid)['script']['diff']
        assert digest(src.encode()) == expected
        spec = literal(ast.parse(src), 'SPECS')
        assert [x['unit'] for x in spec] == ids
        specs.update({x['unit']: x for x in spec})
    for u, (producer, first, log_key, receipt_key) in RESUMES.items():
        plan, spec = plans[u], specs[u]
        assert spec['producer'] == producer
        assert all(spec[k] == plan[k] for k in ('seed', 'sequence_id', 'delay_us', 'events'))
        assert plan['expected_original_factor_rows'] == spec['factor_rows']
        task = registry.task(producer)
        assert task['status'] == 'completed' and digest(task['script']['diff'].encode()) == SOURCE_HASHES[producer]
        reader = producer if u == 41 else READBACK
        assert registry.task(reader)['status'] == 'completed'
        proof, archive_ref = registry.receipt(reader, f'unit{u}-independent-archive-readback')
        proof = json.loads(proof)
        seal = metadata_for(task, f'unit{u}-complete-resume')
        assert proof['archive'] == dict(bytes=seal['content_size'], sha256=seal['hash'])
        if 'archive' in spec:
            assert spec['archive'] == proof['archive']
        else:
            assert u == 41 and proof['archive'] == CORRECTED_41_ARCHIVE
        assert (proof['producer'], proof['unit'], proof['events'], proof['factor_rows']) == (
            producer, u, plan['events'], spec['factor_rows'])
        assert proof['sqlite_quick_check'] == 'ok' and proof['all_event_ids_and_serialized_outputs_verified'] is True
        body, term_ref = registry.receipt(producer, f'unit{u}-{receipt_key}')
        terminal = json.loads(body)
        if u != 41:
            assert terminal['unit'] == u and terminal['exit_code'] == 0
            if 'archive' in terminal:
                assert all(terminal['archive'][k] == v for k, v in proof['archive'].items())
            else:
                assert terminal['artifacts'][seal['key']] == proof['archive']
        reg, sha, manifest, entry = unit_runtime(registry, u, producer, ast.parse(task['script']['diff']), terminal, baseline)
        assert set(baseline) == set(manifest)
        for module in ['fusion.py', 'tracking_v2.py']:
            assert manifest[MODULES + module] == baseline[MODULES + module]
        label, = [k for k in ('before', 'after') if manifest[forest] == forest_versions[k]]
        result.append(dict(unit=u, case=[spec[k] for k in ('seed', 'sequence_id', 'delay_us')],
                           producer=producer, producer_source_sha256=SOURCE_HASHES[producer], archive=identity(producer, seal),
                           archive_readback=archive_ref, database=proof['database'], receipt=term_ref, package=reg,
                           runtime_manifest_sha256=sha, runtime_sources_read=151, production=entry,
                           state_materialization='ordered-prefix-cache' if label == 'after' else 'original',
                           journal=journal(registry, producer, u, first, log_key, plan)))
    assert set(specs) == set(RESUMES)
    doc = dict(scope='Ten final production resume intervals and archives. Earlier checkpoints and prefixes are outside this scan.',
               plan_sha256=PLAN, units=result, resumed_events=sum(r['journal']['events'] for r in result),
               unchanged_fusion_sources={k: baseline[MODULES+k] for k in ('fusion.py','tracking_v2.py')},
               numerical_ci_evaluations_in_this_readback=0, formal_coverage_added=0)
    output = ROOT / 'current-ten-ci-resume-readback.json'
    data = encoded(doc)
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, output)
        except FileExistsError:
            assert output.read_bytes() == data
    assert output.read_bytes() == data
    print('Ten final resumes verified', doc['resumed_events'], digest(data))


if __name__ == '__main__':
    main()
