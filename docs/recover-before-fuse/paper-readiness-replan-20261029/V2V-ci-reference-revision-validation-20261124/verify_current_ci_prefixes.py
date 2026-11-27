"""Read back the original and checkpoint intervals of the ten active V2V cases.

Only source packages, event schedules, logs and registered Linux receipts are read.
The original SQLite member of a mixed staged publication is reported separately
when the registered worker verified the staged copy, but not its upstream archive.
"""
import ast
import json
import os
from tempfile import NamedTemporaryFile

from verify_current_ci_resume_paths import checked_members, pin
from verify_original_input_bindings import INPUTS, source_file
from verify_resumed_runtime_sources import (
    FROZEN, PLAN, PREVIOUS, ROOT, Registry, digest, encoded, identity, literal,
    metadata_for, pinned,
)
from handoff_independent_units81 import routes

INPUT_PROOF = 'bac0ed719fec99a59a410373dc081d55a9c2d438639a0591dd4b475bfc1e2d87'
FINAL_PROOF = '066193122b76f343a3a82a373accd184789e2fd84c7dba2560c0b6a80b7178e8'
SLOT_A = 'fe03fffd66d84eaf9914e7e3b348eeb9'
SLOT_B = 'a13901d7508e4f9ba3511070d90afa0c'
EVENT_14 = 'f4b6209084384641bfa29216a8c63b2e'
EVENT_41 = 'd141c5726ebb40a0938fc40f4c324294'
EVENT_53 = '54ed086dc150464687dae59f9973d601'
MIDDLE_77 = '1b0a4e8285454207880860569fde33ed'
ORIGINS = {
    5: ('d730774aadd849879a2f3e8244f87f2b', 272, SLOT_A),
    14: ('7252c38f91b240858e9fec44393c8b87', 272, EVENT_14),
    23: ('7a073642b98c4e66936f90300c6de343', 273, SLOT_A),
    32: ('6989d3b83d9549ceb7b0f25ed4971a8b', 275, SLOT_A),
    41: ('227e1d92b95840deb2790783da402f77', 275, EVENT_41),
    50: ('3fa9e9b6ec6743cdacad4c72ee4b057a', 276, SLOT_B),
    53: ('73ef4c7dfdf9478ab3c6e52a28661273', 68, EVENT_53),
    59: ('10a937b0a54e4781946c0c1676b259ea', 285, SLOT_B),
    68: ('4c619ddc324d4106965fbe123a97c050', 285, SLOT_B),
    77: ('65ca3f2c212748feb036b2bccb3ecf26', 287, SLOT_A),
}


def named(registry, task, key):
    return identity(task, metadata_for(registry.task(task), key))


def receipt(registry, task, key):
    body, ref = registry.receipt(task, key)
    return json.loads(body), ref


def size_hash(ref):
    return {k: ref[k] for k in ('bytes', 'sha256')}


def records(body):
    return [json.loads(line) for line in body.splitlines() if line.startswith(b'{') and line.endswith(b'}')]


def schedule(plan, entry):
    cases = json.loads((INPUTS / f"seed{plan['seed']}-deployment-plan.json").read_bytes())['cases']
    case, = [c for c in cases if c['case_index'] == entry['case_index']]
    full = case['original_bindings']['schedule']
    assert full['sha256'] == plan['full_schedule_sha256']
    rows = [(e, line) for line in source_file(full).splitlines(keepends=True)
            if (e := json.loads(line))['sequence_id'] == plan['sequence_id']]
    assert digest(b''.join(line for _, line in rows)) == plan['partition_original_bytes_sha256'] == entry['original_partition_sha256']
    assert len(rows) == plan['events'] == entry['events']
    events = [e for e, _ in rows]
    ids = [e['event_id'] for e in events]
    assert ids == [f"nominal-10hz:{plan['sequence_id']}:{i:06d}" for i in range(len(ids))]
    canonical = json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return ids, digest(canonical)


def cold_prefix(r, u, source, count, plan, events_hash):
    task = source['id']
    assert source['status'] == 'failed'

    def read(key):
        record = metadata_for(source, key)
        ref = identity(task, record)
        data = r.client.read_artifact(record)
        assert pin(data) == size_hash(ref)
        return data, ref

    data, manifest = read('actual-production-runtime-manifest')
    assert manifest['sha256'] == PREVIOUS and data == (FROZEN / 'actual-runtime-manifest.json').read_bytes()
    assert len(json.loads(data)['sources']) == 151
    solo = u in (5, 14)
    log_key = 'complete-unit-log' if solo else f'unit{u}-replay-log'
    partial = identity(task, metadata_for(source, 'failed-partial-unit' if solo else f'unit{u}-failed-partial'))
    raw, log = read(log_key)
    progress = [d for d in records(raw) if d.get('kind') == 'rbf_experiment_progress_v1']
    counts = [d['completed'] for d in progress]
    assert counts and counts[0] == 0 and counts[-1] == count and counts == sorted(counts)
    for d in progress:
        assert d['total'] == plan['events'] and d['context']['sequence_ids'] == [plan['sequence_id']]
        assert d['context']['events_sha256'] == events_hash
    result = dict(events=count, ordinals=[0, count-1], schedule_sha256=events_hash, log=log,
                  progress_records=len(counts), failed_partial_archive=partial, runtime_manifest=manifest)
    if not solo:
        results, ref = read('parallel-replay-registered-results')
        slot = json.loads(results)[str(u)]
        assert slot['exit_code'] != 0 and slot['gpu_uuid']
        for label, item in [('log', log), ('failed-partial', partial)]:
            assert slot['artifacts'][label] == dict(name=item['key'], **size_hash(item))
        result['slot_receipt'] = ref
    return result


def structure(r, row, plan):
    u = row['unit']
    tid = routes(u)['structure']
    history, history_ref = receipt(r, tid, f'unit{u}-structural-checkpoint-history-readback')
    oracle, oracle_ref = receipt(r, tid, f'unit{u}-independent-structure')
    assert history['unit'] == u and history['producer'] == row['producer']
    assert history['database'] == row['database'] and history['archive'] == size_hash(row['archive'])
    assert history['checkpoint_events'] == row['journal']['first'] and history['complete_events'] == plan['events']
    assert history['unchanged_historical_factors'] and history['unchanged_observation_rows'] > 0
    assert history['unchanged_logical_prefix_rows'] > 0
    binding, checked = oracle['binding'], oracle['result']
    assert binding['database_sha256'] == checked['database_sha256'] == history['database']['sha256']
    assert (checked['sequence_id'], checked['events']) == (plan['sequence_id'], plan['events'])
    assert binding['kind'] == 'structure' and checked['kind'] == 'rbf_independent_exclusive_forest_structure_mass_recovery_scope_v1'
    assert checked['strict_explicit_residual_partition_pass'] and checked['declared_fixed_support_coverage_pass']
    assert checked['all_padded_mass_arithmetic_independently_verified']
    if u == 53:
        # The original structure oracle records the checked database, while the companion
        # receipt on the same task records the checkpoint and matching prefix of that database.
        assert binding['entry_sha256'] == '1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f'
        link = 'same registered database, sequence and event count on the same verifier task'
    else:
        assert binding['unit'] == u and binding['checkpoint_history_sha256'] == history['matching_history_sha256']
        assert binding['checkpoint_structure_receipt_sha256'] == history_ref['sha256']
        link = 'checkpoint receipt and matching history digests embedded in structure receipt'
    check = history['registered_checkpoint']
    assert check == named(r, check['task'], check['key'])
    return history, dict(history=history_ref, structure=oracle_ref, checkpoint=check, structure_binding=link,
                         expanded_checkpoint_sha256=history['expanded_checkpoint_sha256'],
                         matching_history_sha256=history['matching_history_sha256'],
                         checkpoint_events=history['checkpoint_events'])


def stage_source(r, u, diag, cold, ids, n):
    source, ref = receipt(r, diag, f'unit{u}-source-readback')
    assert source['source_db_verified'] is True and source['task_id'] == cold['task']
    assert source['archive'] == dict(name=cold['key'], **size_hash(cold))
    assert (source['committed_events'], source['last_event_id'], source['next_event']) == (n, ids[n-1], ids[n])
    return source['source_members']['sequence-0.sqlite'], ref


def input_files(r, package):
    verified, files, _ = checked_members(r, package['task'], package['key'], '', '', declaration=package)
    assert verified == package
    return files


def bridge(r, row, history, cold, ids):
    u = row['unit']
    _, n, diag = ORIGINS[u]
    checkpoint = history['registered_checkpoint']
    final_files = input_files(r, row['package'])
    result = dict(task=diag, event=ids[n], first=n, last=history['checkpoint_events']-1, resume_package=row['package'])
    if diag in (SLOT_A, EVENT_41):
        result['original_database'], result['original_archive_member_readback'] = stage_source(r, u, diag, cold, ids, n)

    if diag in (SLOT_A, SLOT_B, EVENT_53):
        terminal, term_ref = receipt(r, diag, f'unit{u}-terminal.json')
        assert terminal['historical_events_unchanged'] and terminal['original_database_unchanged']
        assert terminal['event_id'] == ids[n] and 0 < terminal['state_updates'] <= terminal['max_replay_operations'] == 65536
        out = named(r, diag, f'unit{u}-diagnostic-copy.sqlite')
        result.update(event_receipt=term_ref, output_database=out)

    if diag == SLOT_A:
        name = 'previous-readback' if u == 77 else 'verified-slot-readback'
        read = json.loads(final_files[f'candidate/{name}.json'])
        assert read['diagnostic_readback_passed'] and read['task_id'] == diag
        assert (read['event_id'], read['historical_events_verified'], read['committed_events']) == (ids[n], n, n+1)
        assert read['artifacts']['diagnostic-copy.sqlite'] == size_hash(out)
        assert read['artifacts']['source-readback'] == size_hash(result['original_archive_member_readback'])
        assert read['artifacts']['terminal.json'] == size_hash(term_ref)
        if u != 77:
            assert checkpoint == out
        else:
            continuation = literal(ast.parse(r.task(MIDDLE_77)['script']['diff']), 'CONTINUATIONS')[77]
            assert continuation['batch'] == diag and continuation['database'] == size_hash(out)
            assert continuation['event'] == n and continuation['readback'] == read
            log, ref = r.receipt(MIDDLE_77, 'unit77-event287-log')
            events = [x for x in records(log) if 'ordinal' in x]
            assert [x['ordinal'] for x in events] == list(range(n+1, history['checkpoint_events']))
            assert all(x['event_id'] == ids[x['ordinal']] and 0 < x['state_updates'] <= 65536 for x in events)
            b = json.loads(final_files['candidate/event296-checkpoint-binding.json'])
            assert b['source_task'] == checkpoint['task'] == MIDDLE_77
            assert b['archive'] == dict(name=checkpoint['key'], **size_hash(checkpoint))
            assert b['committed_events'] == history['checkpoint_events'] and b['next_event_id'] == ids[b['committed_events']]
            assert b['database']['sha256'] == history['expanded_checkpoint_sha256']
            assert b['history_sha256'] == history['matching_history_sha256']
            result['additional_events'] = dict(task=MIDDLE_77, first=n+1, last=b['committed_events']-1, journal=ref)
    elif diag in (SLOT_B, EVENT_53):
        tree = ast.parse(r.task(diag)['script']['diff'])
        slot = literal(tree, 'SLOTS')[u]
        end, ref = receipt(r, diag, f'unit{u}-slot-terminal')
        assert end['slot_passed'] and end['exit_code'] == 0 and end['runner_sha256'] == slot['runner_sha256']
        db_key = out['key'] if diag == SLOT_B else 'diagnostic-copy.sqlite'
        assert end['artifacts'][db_key] == size_hash(out) and out == checkpoint
        assert slot['event'] == n and slot['historical_events'] == n
        result['slot_receipt'] = ref
        if diag == SLOT_B:
            worker = literal(tree, 'SLOT_WORKERS')[u]
            assert digest(worker.encode()) == end['slot_worker_sha256'] == slot['slot_worker_sha256']
            pins = literal(ast.parse(worker), 'PINS')
            assert pins['producer'] == cold['task'] and slot['checkpoint'] == cold
            assert pins['partial'] == dict(name=cold['key'], **size_hash(cold))
            assert "verify(source,PINS['db'])" in worker and f"complete-unit-{u:04d}/replay/sequence-0.sqlite" in worker
            prep = json.loads(final_files['candidate/preparation-receipt.json'])
            link = json.loads(final_files['candidate/verified-continuation-source.json'])
            assert prep['original_database'] == pins['db'] and link['checkpoint'] == size_hash(out)
            assert link['diagnostic_task'] == diag and link['first_remaining_ordinal'] == n+1
            result.update(original_database=pins['db'], archive_member_verifying_worker_sha256=end['slot_worker_sha256'])
        else:
            read = json.loads(final_files['candidate53/event68-readback.json'])
            assert read['slot_receipt'] == end and read['diagnostic_readback_passed'] and read['independent_numeric_passed']
            assert (read['task_id'], read['event_id'], read['historical_events_verified'], read['committed_events']) == (diag, ids[n], n, n+1)
            assert read['historical_sha256'] == slot['history_sha256'] and read['artifacts']['diagnostic-copy.sqlite'] == size_hash(out)
            pub = slot['package']
            assert pub == named(r, pub['task'], pub['key']) and pub['sha256'] == end['input_sha256']
            result.update(original_database=slot['original_database'], staged_input=pub,
                          upstream_archive_member_readback_pending=True)
    elif diag == EVENT_41:
        read, ref = receipt(r, diag, 'unit41-independent275-registered-readback')
        pose, pose_ref = receipt(r, diag, 'unit41-production-pose-gate')
        run, run_ref = receipt(r, row['producer'], 'unit41-resume-from275-dispatch')
        converted, convert_ref = receipt(r, row['producer'], 'unit41-corrected-275-conversion')
        assert pose['passed'] and pose['feature_index'] == 195 and read['independent_window_passed']
        assert read['task'] == diag and read['event'] == ids[n] and (read['rows'], read['dim'], read['values']) == (128, 203, 25984)
        assert read['database']['sha256'] == history['expanded_checkpoint_sha256'] and read['archive'] == size_hash(checkpoint)
        assert run['source_task'] == checkpoint['task'] == diag and run['source_archive'] == read['archive']
        assert run['independent_receipt'] == size_hash(ref) and run['pose_gate'] == size_hash(pose_ref)
        assert converted['binding']['database'] == read['database'] and run['first'] == n+1
        result.update(event_receipt=ref, pose_gate=pose_ref, resume_dispatch=run_ref, converted_checkpoint=convert_ref)
    else:
        assert diag == EVENT_14
        publisher = 'ab46153cee724a2596572f0c574f7dd9'
        pack = named(r, publisher, 'single-event-candidate')
        files = input_files(r, pack)
        contract = json.loads(files['single-event-contract.json'])
        assert contract['source_task'] == cold['task'] and contract['event']['event_id'] == ids[n]
        assert contract['event_ordinal'] == n and contract['original_database_head']['committed_events'] == n
        archive = contract['failed_archive']
        assert (archive['task'], archive['artifact'], size_hash(archive)) == (cold['task'], cold['key'], size_hash(cold))
        assert archive['member'] == 'complete-unit-0014/replay/sequence-0.sqlite'
        entry = files['diagnostic_clearml_entry.py']
        assert b"verify(database, contract['original_database'])" in entry and b'download_original_failed_archive(original, root, contract)' in entry
        loader, loader_ref = receipt(r, diag, 'single-event-loader-terminal')
        assert loader['status'] == 'diagnostic_entry_returned' and loader['source_package_sha256'] == pack['sha256']
        output = named(r, diag, 'single-transaction-diagnostic')
        binding, ref = receipt(r, checkpoint['task'], 'verified-checkpoint-binding')
        later = json.loads(final_files['contract.json'])
        assert later['source_task'] == binding['registered_source_task'] == diag
        assert size_hash(later['failed_archive']) == size_hash(output) and binding['original_archive_sha256'] == output['sha256']
        assert binding['source_database_sha256'] == later['original_database']['sha256']
        assert binding['events'] == n+1 and binding['history_sha256'] == history['matching_history_sha256']
        assert binding['archive'] == size_hash(checkpoint) and binding['converted_database']['sha256'] == history['expanded_checkpoint_sha256']
        result.update(input_package=pack, contract_sha256=digest(files['single-event-contract.json']),
                      archive_member_verifying_worker_sha256=digest(entry), original_database=contract['original_database'],
                      loader_terminal=loader_ref, output_archive=output, converted_checkpoint=ref)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Source verification requires enabled assertions')
    plans = pinned(ROOT / 'validation-plan.json', PLAN)['units']
    inputs = pinned(ROOT / 'all81-original-input-readback.json', INPUT_PROOF)['units']
    finals = pinned(ROOT / 'current-ten-ci-resume-readback.json', FINAL_PROOF)['units']
    assert set(ORIGINS) == {x['unit'] for x in finals}
    r = Registry()
    origin_ids = sorted({task for task, _, _ in ORIGINS.values()})
    fields = ['id', 'status', 'execution.artifacts']
    sources = {s['id']: s for s in r.client._api('tasks.get_all', {'id': origin_ids, 'only_fields': fields})['tasks']}
    assert set(sources) == set(origin_ids)
    rows = []
    for row in finals:
        u = row['unit']
        plan = plans[u]
        assert plan['unit'] == u
        task, n, _ = ORIGINS[u]
        ids, events_hash = schedule(plan, inputs[str(u)])
        cold = cold_prefix(r, u, sources[task], n, plan, events_hash)
        h, structure_ref = structure(r, row, plan)
        middle = bridge(r, row, h, cold['failed_partial_archive'], ids)
        tail = row['journal']
        assert middle['first'] == n and middle['last'] == n + (8 if u == 77 else 0)
        assert tail['first'] == middle['last']+1 and tail['last'] == len(ids)-1
        intermediate_events = middle['last'] - middle['first'] + 1
        assert n + intermediate_events + tail['events'] == len(ids)
        rows.append(dict(unit=u, events=len(ids), cold=cold, bridge=middle, final_interval=tail,
                         checkpoint_history_readback=structure_ref))
        print('Verified intervals', u, n, intermediate_events, tail['events'], flush=True)
    totals = dict(original=sum(v['cold']['events'] for v in rows),
                  intermediate=sum(v['bridge']['last']-v['bridge']['first']+1 for v in rows),
                  final=sum(v['final_interval']['events'] for v in rows))
    assert totals == dict(original=2568, intermediate=18, final=579)
    pending = [x['unit'] for x in rows if x['bridge'].get('upstream_archive_member_readback_pending')]
    assert pending == [53]
    doc = dict(original_schedule_readback_sha256=INPUT_PROOF, final_resume_readback_sha256=FINAL_PROOF,
               intervals=totals, total_events=sum(totals.values()), units=rows, upstream_archive_member_readback_pending=pending,
               scope='Production event-range and checkpoint provenance. No new whole-unit acceptance or CI numerical result.',
               numerical_recomputations=0, added_formal_units=0)
    raw = encoded(doc)
    dest = ROOT / 'current-ten-ci-prefix-readback.json'
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, dest)
        except FileExistsError:
            assert dest.read_bytes() == raw
    assert dest.read_bytes() == raw
    print('Verified', totals, digest(raw))


if __name__ == '__main__':
    main()

