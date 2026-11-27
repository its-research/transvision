"""Bind the registered original, checkpoint and resumed producers of historical units 35, 62 and 80.

This reads source code and small ClearML receipts. Unit 35's mixed publication is
read only through its source prefix. No archived SQLite payload is opened here.
"""
import ast
import base64
from contextlib import contextmanager
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request

ROOT = Path(__file__).resolve().parent
READBACKS = ROOT.parent / 'V2V-clearml-readbacks-20261124'
sys.path.insert(0, str(READBACKS))
from collect_verified_coverage import ClearML, digest, encoded, FILES, FILES_NETLOCS, metadata_for

HISTORICAL = '4b1996b80a67360736ce8155b5fd1e635b923b9a1beea2af8b428f54f7708915'
ROUTES = '2fe70d84c369a430b29b88c71115e61b5fc8c02a88c384e63adac32f3fda3d0d'
PLAN = '49cc0fbb56649c3be797a59e07fcfa0af4a172329940aa1a64fd5d5599849ce5'
PREVIOUS = 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
CACHED = '515c8f6811eccf8e53a219aa1e9bbb4a6735f05d9a2bfdaeb7ddcbe40dd72927'
FROZEN = ROOT.parents[1] / 'V2V-state-before-filter-optimization-20261027/full-unit4-retry-preparation/local-overlay-source-check-v1'
MODULES = 'transvision/models/event_track_v2x/'
CHECKPOINTS = {
    35: (68, '785b68abeba54d62a6f8ecfbd48b3a34', 'candidate/run_event68_worker.py'),
    62: (330, 'a82270c863d44aaeb3f9adf452506ab7', 'candidate/run_unit62_event330_worker.py'),
    80: (331, '4b4cd71a68694269aac1260e9a835294', 'candidate80/run_event331_worker.py'),
}
PACKAGES = {
    35: ('61a3f9c034c64e0fa54b4d9ea578f378', 'unit35-event68-inputs', 172896636,
         '513ba232a7a18c1f6f6f1cbc2aef284f5645263e09f4c0b8ca08cf222e74cd27'),
    62: ('c499ae43442a431f99033504664a81b0', 'diagnostic-code', 508076,
         '1e7a2140f79e8cb43ebc9bb2527553a1dada9f4cfcd3fb32fde7ab5da43e83b8'),
    80: ('4b4cd71a68694269aac1260e9a835294', 'unit80-event331-inputs', 1404396,
         '407087435637ad97aefad765baf3c5961563710bb25b8ae50d77f540299832d9'),
}
CHANGED = {
    'persistent_beam_tracking.py': ['PersistentBeamTracker._component_inference'],
    'persistent_component_store.py': ['PersistentComponentStore.activate_kernel'],
    'persistent_forest.py': ['PersistentForestTracker._ensure_state', 'PersistentForestTracker.step'],
}


def pinned(path, expected):
    data = path.read_bytes()
    assert digest(data) == expected
    return json.loads(data)


def identity(task, artifact):
    return dict(task=task, key=artifact['key'], bytes=artifact['content_size'], sha256=artifact['hash'])


class Registry:
    def __init__(self):
        self.client = ClearML()

    @lru_cache(maxsize=24)
    def task(self, tid):
        fields = ['id', 'name', 'status', 'script.diff', 'execution.artifacts']
        task, = self.client._api('tasks.get_all', {'id': [tid], 'only_fields': fields})['tasks']
        assert task['id'] == tid
        return task

    def receipt(self, tid, key):
        artifact = metadata_for(self.task(tid), key)
        data = self.client.read_artifact(artifact)
        ref = identity(tid, artifact)
        assert len(data) == ref['bytes'] and digest(data) == ref['sha256']
        return data, ref

    @contextmanager
    def sources(self, unit):
        tid, key, size, sha = PACKAGES[unit]
        art = metadata_for(self.task(tid), key)
        assert (art['content_size'], art['hash']) == (size, sha)
        if unit != 35:
            blob, _ = self.receipt(tid, key)
            with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as bundle:
                yield bundle
            return
        # The mixed publication starts with the 151 runtime sources, preparation and runner.
        # Do not fetch the database, cache or model from the rest of this file.
        uri = urlsplit(art['uri'])
        assert uri.scheme == 'http' and uri.netloc in FILES_NETLOCS and not uri.query and not uri.fragment
        request = Request(urlunsplit(('http', urlsplit(FILES).netloc, uri.path, '', '')), headers={
            'Authorization': self.client.authorization, 'Range': 'bytes=0-1199999', 'Accept-Encoding': 'identity',
        })
        with self.client.opener.open(request, timeout=30) as response:
            assert response.status == 206 and response.headers['Content-Range'] == f'bytes 0-1199999/{size}'
            with tarfile.open(fileobj=response, mode='r|gz') as bundle:
                yield bundle


def functions(source):
    return {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


def literal(tree, name):
    row, = [n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name]
    return ast.literal_eval(row.value)


def embedded(fn, target):
    call, = [v for v in ast.walk(fn) if isinstance(v, ast.Call) and ast.unparse(v.func) == target + '.write_bytes']
    decode, = call.args
    assert ast.unparse(decode.func) == 'base64.b64decode' and len(decode.args) == 1
    return base64.b64decode(ast.literal_eval(decode.args[0]), validate=True)


def class_methods(code):
    out = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    out[node.name + '.' + method.name] = ast.dump(method, include_attributes=False)
    return out


def load_runtime(registry, unit, previous):
    base = 'candidate/runtime-overlay/'
    manifest_name = 'candidate/runtime-overlay-manifest.json'
    prep_name = 'candidate80/source-binding.json' if unit == 80 else 'candidate/preparation-receipt.json'
    selected = {base + name for name in previous}
    selected.update((manifest_name, prep_name, CHECKPOINTS[unit][2]))
    if unit == 80:
        selected.add('candidate80/stage_worker_database.py')
    files = {}
    with registry.sources(unit) as bundle:
        for member in bundle:
            if member.name not in selected:
                continue
            assert member.isfile() and member.name not in files and member.size <= 400000
            blob = bundle.extractfile(member).read()
            assert len(blob) == member.size
            files[member.name] = blob
            if unit == 35 and len(files) == len(selected):
                break
    assert set(files) == selected and digest(files[manifest_name]) == CACHED
    manifest = json.loads(files[manifest_name])['sources']
    assert set(manifest) == set(previous) and len(manifest) == 151
    differences = {}
    for name, pin in manifest.items():
        blob = files[base + name]
        assert (len(blob), digest(blob)) == (pin['bytes'], pin['sha256'])
        if previous[name] == pin:
            continue
        filename = Path(name).name
        assert filename in CHANGED and name == MODULES + filename
        original = (FROZEN / 'runtime' / name).read_bytes()
        assert (len(original), digest(original)) == (previous[name]['bytes'], previous[name]['sha256'])
        old, new = class_methods(original), class_methods(blob)
        assert set(old) == set(new)
        methods = sorted(k for k in old if old[k] != new[k])
        assert methods == CHANGED[filename]
        differences[name] = dict(before=previous[name], after=pin, changed_methods=methods)
    assert set(differences) == {MODULES + n for n in CHANGED}
    flow = files[base + MODULES + 'persistent_forest.py'].decode()
    assert 'key = (prefix_key, raw)' in flow and 'replay_cache.get(key)' in flow
    assert 'cached = (len(replay_cache) + 1, mean, covariance, time)' in flow
    assert 'prefix_key, mean, covariance, time = cached' in flow
    assert 'self._late_replay_prefix_cache = {}' in flow
    return files, json.loads(files[prep_name]), differences


def validate_runner(source):
    main = functions(source)['main']
    text = ast.unparse(main)
    for token in ('assert len(runtime) == 151', "digest(path) == pin['sha256']",
                  'sys.modules[name] = package', 'ExclusiveCompletionTracker.open(',
                  'PersistentForestCacheStream(', 'stream.step(', 'old_event_digest('):
        assert token in text, token
    return text


def resume_entry(task, unit, registry):
    loader = task['script']['diff']
    tree = ast.parse(loader)
    slot_ref = None
    if unit == 35:
        slot = literal(tree, 'SLOTS')[unit]
        source = literal(tree, 'SLOT_WORKERS')[unit]
        source_sha = digest(source.encode())
        assert source_sha == slot['slot_worker_sha256']
        draft = registry.task(slot['draft_id'])['script']['diff'].encode()
        assert digest(draft) == slot['draft_sha256']
        terminal, slot_ref = registry.receipt(task['id'], 'unit35-slot-terminal')
        result = json.loads(terminal)
        assert result['unit'] == unit and result['slot_passed'] is True and result['exit_code'] == 0
        assert result['slot_worker_sha256'] == source_sha and result['source_worker_sha256'] == slot['draft_sha256']
        tree = ast.parse(source)
    fn, = [v for v in tree.body if isinstance(v, ast.FunctionDef) and v.name == 'main']
    runner = embedded(fn, 'runner')
    proof = embedded(fn, 'proof')
    if unit == 35:
        before, after = literal(tree, 'FOUR_CARD_ASSERTION').encode(), literal(tree, 'SLOT_ASSERTION').encode()
        assert len(before) and runner.count(before) == 1
        assert digest(runner) == slot['original_runner_sha256'] == literal(tree, 'RUNNER_SOURCE_SHA')
        runner = runner.replace(before, after)
        assert digest(runner) == slot['runner_sha256'] == result['runner_sha256'] == literal(tree, 'RUNNER_SHA')
        assert 'patch_runner(runner)' in ast.unparse(fn)
    text = ast.unparse(fn)
    assert "'--resume-after-verified-event'" in text and 'str(runner)' in text and 'subprocess.Popen(' in text
    assert f"'unit{unit}-complete-resume'" in text and f"'unit{unit}-resume-log'" in text
    return runner, json.loads(proof), digest(proof), slot_ref


def event_progress(log, unit, first, plan):
    parsed = []
    for line in log.decode().splitlines():
        if line.startswith('{'):
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(doc, dict):
                parsed.append(doc)
    final = parsed.pop()
    assert final['events'] == plan['events'] == 375 and final['resumed_events'] == 375 - first
    assert final['factor_rows'] == plan['expected_original_factor_rows'] and final['state_replay_upper_bound'] == 65536
    assert final['independent_numeric_accepted'] is False
    assert re.fullmatch('[0-9a-f]{64}', final['factor_rows_sha256'])
    assert [x['ordinal'] for x in parsed] == list(range(first, 375))
    for row in parsed:
        assert row['event_id'] == f"nominal-10hz:{plan['sequence_id']}:{row['ordinal']:06d}"
        assert 0 <= row['state_updates'] <= 65536
    histories = [v for k, v in final.items() if 'history_sha256' in k]
    assert len(histories) == 1 and re.fullmatch('[0-9a-f]{64}', histories[0])
    return final


def verify(registry, unit, history, initial, plan, baseline):
    ordinal, diag_id, diag_name = CHECKPOINTS[unit]
    original_id, = [tid for tid, row in initial.items() if unit in row['selected_units']]
    original = initial[original_id]
    assert original['runtime_manifest_sha256'] == PREVIOUS
    initial_task = registry.task(original_id)
    assert digest(initial_task['script']['diff'].encode()) == original['registered_script_sha256']
    slots, slot_report = registry.receipt(original_id, 'parallel-replay-registered-results')
    slot = json.loads(slots)[str(unit)]
    assert slot['exit_code'] != 0
    partial = metadata_for(initial_task, f'unit{unit}-failed-partial')
    assert slot['artifacts']['failed-partial'] == dict(name=partial['key'], bytes=partial['content_size'], sha256=partial['hash'])

    files, prep, changed = load_runtime(registry, unit, baseline)
    diagnostic = registry.task(diag_id)
    assert diagnostic['status'] == 'completed'
    diag_loader = diagnostic['script']['diff']
    cmd = ast.unparse(functions(diag_loader)['main'])
    assert Path(diag_name).name in cmd
    validate_runner(files[diag_name])
    expected_event = f"nominal-10hz:{plan['sequence_id']}:{ordinal:06d}"
    assert prep['event_id'] == expected_event
    if unit == 80:
        staged = json.loads(registry.receipt(diag_id, 'unit80-source-readback')[0])
        assert staged['task_id'] == prep['source_task'] == original_id and staged['archive'] == prep['failed_archive'] == slot['artifacts']['failed-partial']
        assert staged['source_members'] == prep['failed_members'] and staged['committed_events'] == ordinal
        input_pin = staged['source_members']['sequence-0.sqlite']
        bridge = 'registered diagnostic full archive and member readback'
    else:
        input_pin = prep['original_database']
        assert prep['original_database_head']['committed_events'] == ordinal
        if unit == 62:
            pins = literal(ast.parse(diag_loader), 'PINS')
            assert pins['producer'] == original_id and pins['partial'] == slot['artifacts']['failed-partial']
            assert pins['db'] == input_pin
            assert "verify(source, PINS['db'])" in cmd and "tar.getmember('complete-unit-0062/replay/sequence-0.sqlite')" in cmd
            bridge = 'registered completed worker verified original archive and database member'
        else:
            assert prep['runtime_manifest']['sha256'] == PREVIOUS and "'source.sqlite'" in cmd
            bridge = 'registered diagnostic verified staged database; direct original archive member readback pending'

    resumed = registry.task(history['producer'])
    runner, proof, proof_sha, slot_ref = resume_entry(resumed, unit, registry)
    text = validate_runner(runner)
    assert proof['task_id'] == diag_id and f'[{ordinal+1}:]' in text
    for label, spec in proof['artifacts'].items():
        key = f'unit{unit}-{label}'
        meta = metadata_for(diagnostic, key)
        assert (meta['content_size'], meta['hash']) == (spec['bytes'], spec['sha256'])
    raw, terminal_ref = registry.receipt(diag_id, f'unit{unit}-terminal.json')
    terminal = json.loads(raw)
    assert terminal['original_database_unchanged'] and terminal['historical_events_unchanged']
    assert terminal['event_id'] == expected_event and 0 <= terminal['state_updates'] <= terminal['max_replay_operations'] == 65536
    receipt = proof['artifacts']['diagnostic-copy.sqlite']
    log, logref = registry.receipt(resumed['id'], f'unit{unit}-resume-log')
    final = event_progress(log, unit, ordinal + 1, plan)
    seal = metadata_for(resumed, f'unit{unit}-complete-resume')
    assert history['current_archive'] == dict(key=seal['key'], bytes=seal['content_size'], sha256=seal['hash'])
    if unit == 35:
        slot_accepted = json.loads(registry.receipt(resumed['id'], slot_ref['key'])[0])
        for key, ref in [(seal['key'], seal), (logref['key'], metadata_for(resumed, logref['key']))]:
            assert slot_accepted['artifacts'][key] == dict(bytes=ref['content_size'], sha256=ref['hash'])
    else:
        assert resumed['status'] == 'completed'
    publication = PACKAGES[unit]
    report = dict(unit=unit, case=history['case'],
                  original=dict(task=original_id, runtime_sha256=PREVIOUS, events=ordinal,
                                partial=identity(original_id, partial), slot_readback=slot_report,
                                staged_database=input_pin, archive_to_staged_database=bridge),
                  checkpoint=dict(event=ordinal, task=diag_id, code_sha256=digest(diag_loader.encode()),
                                  runner_sha256=digest(files[diag_name]), runtime_sha256=CACHED,
                                  terminal=terminal_ref, output_database=receipt, state_updates=terminal['state_updates']),
                  resume=dict(task=resumed['id'], source_sha256=digest(resumed['script']['diff'].encode()),
                              runner_sha256=digest(runner), runtime_sha256=CACHED, checkpoint_readback_sha256=proof_sha,
                              first_event=ordinal+1, last_event=374, terminal=final, log=logref, slot_receipt=slot_ref,
                              archive=identity(resumed['id'], seal), historical_database=history['historical_database']),
                  package=dict(task=publication[0], key=publication[1], bytes=publication[2], sha256=publication[3],
                               current_read='151 runtime files, preparation and diagnostic read by HTTP range' if unit == 35 else 'full small source package SHA-256'))
    return report, changed


def main():
    if not __debug__:
        raise RuntimeError('Validation assertions are required')
    prior = pinned(ROOT / 'historical-66-production-ci-routes.json', ROUTES)
    identities = pinned(READBACKS / 'historical-source-recovery/historical-resumed-archive-identities.json', HISTORICAL)
    plans = pinned(ROOT / 'validation-plan.json', PLAN)['units']
    plans = {p['unit']: p for p in plans}
    baseline = pinned(FROZEN / 'actual-runtime-manifest.json', PREVIOUS)['sources']
    registry = Registry()
    rows = []
    changed = None
    for unit in CHECKPOINTS:
        row, differences = verify(registry, unit, identities['records'][str(unit)], prior['production_entry_points'], plans[unit], baseline)
        if changed is not None:
            assert changed == differences
        rows.append(row)
        changed = differences
    report = dict(scope='Three historical checkpoint and resume CI routes', previous_66_source_evidence_sha256=ROUTES,
                  historical_archive_identity_evidence_sha256=HISTORICAL, registered_runtime_source_files=151,
                  original_runtime_sha256=PREVIOUS, resumed_runtime_sha256=CACHED, changed_sources=changed, units=rows,
                  cache_scope='exact ordered raw observation prefix within one kernel activation; cache hits do not incur a new state charge',
                  numerical_consistency_proven=False, original_archive_member_current_readback_missing=[35], added_coverage=0)
    data = encoded(report)
    out = ROOT / 'historical-resumed-ci-routes.json'
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, out)
        except FileExistsError:
            assert out.read_bytes() == data
    assert out.read_bytes() == data
    print('Verified three checkpoint and resume routes;', digest(data))


if __name__ == '__main__':
    main()

