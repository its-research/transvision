"""One bounded observation of the first19 batch; no experiment operations."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
T = HERE.parent / 'priority-source-aware-transition'
BASE = T / 'five-scope-progress-20261029T2346-collected0056.json'
BASE_SHA = '26b9b6b84f51714a6e045a2417decf5ee35b90c9b6cadfdd2683f26e60ec348d'
RUNNER = T / 'run_remaining_five_scope_sequence_once.py'
RUNNER_SHA = 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26'
COLLECTOR = T / 'collect_remaining_five_scope_sequence.py'
COLLECTOR_SHA = '9881811dad18c5d2b005702a32fe5ff59eea1977fe41bea1bdc7cedc6576c329'

def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

def read(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())

def write(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write('\n')


def collect_readonly_state_inventory(sequence, source_row):
    """Count once, from a previously SHA-admitted staged DB; never recompute states."""
    import sqlite3
    folder = HERE / ('sequence' + sequence)
    source_path = folder / 'source-readback.json'
    source_identity = ref(source_path)
    source = read(source_identity)
    expected = next(x for x in source_row['storage']['members'] if x['path'].endswith('.sqlite'))
    database = source['database']
    path = Path(database['path'])
    assert path == folder / ('original-' + sequence + '.sqlite')
    assert not any(x.is_symlink() for x in (path, *path.parents))
    assert source['original_metadata_and_all_database_bytes_unchanged'] is True
    assert database['sha256'] == expected['sha256']
    assert database['bytes'] == expected['bytes'] == path.stat().st_size
    before = path.stat()
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        components = [x[0] for x in db.execute('SELECT component FROM component_catalog ORDER BY component')]
        assert components and all(type(c) is int and c >= 0 for c in components)
        assert components == sorted(set(components))
        rows = [dict(component=c, states=db.execute(f'SELECT COUNT(*) FROM pc{c}_states').fetchone()[0])
                for c in components]
        events = db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
    after = path.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
    assert ref(source_path) == source_identity
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    result = dict(at=now.isoformat(), sequence=sequence,
        source_expected_database_sha256=database['sha256'], database_bytes=database['bytes'],
        new_full_DB_SHA_computed=False, query_only_inventory=True,
        all_component_state_counts=rows, total_states=sum(x['states'] for x in rows),
        total_components=len(rows), events=events, source_readback_ref=source_identity,
        numeric_recomputation_performed=False, scientific_acceptance=False)
    output = HERE / ('sequence' + sequence + '-state-count-denominator-' + now.strftime('%Y%m%dT%H%M%S%f') + '.json')
    write(output, result)
    return output


def component_reporting_inventory(sequence, latest, source_row):
    """Explain coarse progress without inferring completion of an active component."""
    paths = sorted(HERE.glob('sequence'+sequence+'-state-count-denominator-*.json'))
    if not latest or latest.get('stage') != 'fresh_state':
        return None
    if not paths:
        paths = [collect_readonly_state_inventory(sequence, source_row)]
    identity = ref(paths[-1])
    inventory = read(identity)
    database = next(x for x in source_row['storage']['members'] if x['path'].endswith('.sqlite'))
    assert inventory['sequence'] == sequence
    assert inventory['source_expected_database_sha256'] == database['sha256']
    assert inventory['database_bytes'] == database['bytes']
    rows = inventory['all_component_state_counts']
    assert rows and all(type(x['component']) is int and x['component'] >= 0
                        and type(x['states']) is int and x['states'] >= 0 for x in rows)
    components = [x['component'] for x in rows]
    assert components == sorted(set(components))
    progress = latest.get('progress', {})
    completed = progress.get('component')
    states = progress.get('states')
    if type(completed) is not int or type(states) is not int:
        return None
    assert completed in components
    assert sum(x['states'] for x in rows if x['component'] <= completed) == states
    remaining = [x for x in rows if x['component'] > completed]
    return dict(inventory=identity, database_SHA_bound_to_original_manifest=True,
        inventory_not_new_full_database_SHA_readback=True,
        progress_report_granularity='after_each_whole_component',
        last_completed_component=completed, completed_states=states,
        total_states=sum(x['states'] for x in rows),
        remaining_components=remaining,
        next_component_inferred_from_order=remaining[0] if remaining else None,
        within_component_completed_states_unknown=True,
        no_new_scientific_acceptance_from_inventory=True)

def main():
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    assert ref(BASE)['sha256'] == BASE_SHA and ref(RUNNER)['sha256'] == RUNNER_SHA
    assert ref(COLLECTOR)['sha256'] == COLLECTOR_SHA
    report = json.loads(BASE.read_bytes())
    base_done = {item['sequence_id'] for item in report['completed']}
    assert len(base_done) == 27
    allowed = set(report['remaining_five_scope_sequence_ids'])
    assert len(allowed) == 19
    original_plan = read(next(item for item in report['batch_plans']
        if '/remaining36-five-scope-first-attempts-20261029/' in item['path']))
    manifest = read(original_plan['manifest'])
    original_rows = {row['sequence_id']: row for row in manifest['rows']}
    report['previous_snapshot'] = ref(BASE)
    report['at'] = now.isoformat()
    report['active'] = []
    report['failed'] = []
    report['unresolved_attempts'] = []
    report['observer'] = ref(__file__)
    seen = set()
    for path in sorted(HERE.glob('sequence*-dispatch.json')):
        dispatch = json.loads(path.read_bytes())
        seq = dispatch['sequence_id']
        if path.name == 'sequence'+seq+'-collection-dispatch.json':
            continue
        assert path.name == 'sequence'+seq+'-dispatch.json'
        assert seq in allowed and seq not in seen and seq not in base_done
        seen.add(seq)
        out = Path(dispatch['output'])
        assert out == HERE / ('sequence' + seq)
        assert dispatch['entry'] == ref(RUNNER)
        base = dict(sequence_id=seq, started=dispatch['started'], dispatch=ref(path))
        terminal_path = out/'process-exit.json'
        if not terminal_path.exists(): terminal_path = HERE/('sequence'+seq+'-admission-exit.json')
        terminal = read(ref(terminal_path)) if terminal_path.exists() else None
        collection_path = HERE/('sequence'+seq+'-collection-exit.json')
        collection = read(ref(collection_path)) if collection_path.exists() else None
        supervision_path = HERE/('sequence'+seq+'-supervision-result.json')
        supervision = read(ref(supervision_path)) if supervision_path.exists() else None
        receipt_path = out / 'complete-five-scope-readback.json'
        if receipt_path.exists() and collection and collection['exit_code'] == 0 and supervision and supervision['state'] == 'collected_original_five_scopes':
            identity = ref(receipt_path)
            receipt = read(identity)
            assert supervision['sequence_id'] == seq and supervision['receipt'] == identity
            assert supervision['terminal'] == ref(terminal_path)
            assert supervision['collection_terminal'] == ref(collection_path)
            assert collection['entry'] == ref(COLLECTOR)
            assert terminal and terminal['pid'] == dispatch['PID']
            assert receipt['process_exit'] == ref(terminal_path)
            assert receipt['sequence_id'] == seq and receipt['entry'] == ref(RUNNER)
            assert receipt['all_five_numeric_checks_completed_and_read_back']
            assert receipt['original_semantic_ATOL_RTOL'] == [1e-8,1e-8]
            assert not receipt['full46_teacher_admitted'] and not receipt['six_scope_numeric_coverage_for_this_sequence']
            original_row = original_rows[seq]
            database = next(item for item in original_row['storage']['members'] if item['path'].endswith('.sqlite'))
            assert receipt['original_source_task'] == original_row['source_task']
            assert receipt['original_archive']['sha256'] == original_row['archive_sha256']
            assert receipt['original_archive']['bytes'] == original_row['archive_bytes']
            assert receipt['original_database']['sha256'] == database['sha256']
            assert receipt['original_database']['bytes'] == database['bytes']
            assert receipt['events'] == original_row['serialized_counts']['events']
            completion = read(receipt['completion'])
            assert terminal['exit_code'] == 0 and completion['all_five_numeric_checks_passed']
            for stage in completion['stages'].values():
                read(stage['report'])
            report['completed'].append(dict(base, receipt=identity, events=receipt['events'],
                observed_qualified_five_scopes=True, six_scope_numeric_coverage=False,
                measured=receipt['measured'], source_readback_previously_completed=True,
                another_large_input_byte_scan_this_snapshot=False))
            continue
        records = []
        if (out/'progress.jsonl').exists():
            for line in (out/'progress.jsonl').read_text().splitlines():
                try: records.append(json.loads(line))
                except json.JSONDecodeError: pass
        first = next((row for row in records if row['progress'].get('event') == 'scope_begin'),None)
        result = subprocess.run(['ps','-p',str(dispatch['PID']),'-o','pid=,etime=,time=,rss=,state=,command='],capture_output=True,text=True)
        live = result.returncode == 0 and str(RUNNER) in result.stdout and '--sequence '+seq in result.stdout
        collection_process = None
        collection_live = False
        collector_dispatch = HERE/('sequence'+seq+'-collection-dispatch.json')
        if collector_dispatch.exists():
            cd = read(ref(collector_dispatch))
            cp = subprocess.run(['ps','-p',str(cd['PID']),'-o','pid=,etime=,time=,rss=,state=,command='],capture_output=True,text=True)
            collection_live = cp.returncode == 0 and str(COLLECTOR) in cp.stdout and str(out) in cp.stdout
            collection_process = dict(pid=cd['PID'],command_matches=collection_live,output=cp.stdout.strip())
        supervisor_live = False
        if (HERE/'launch.json').exists():
            launch = read(ref(HERE/'launch.json'))
            sp = subprocess.run(['ps','-p',str(launch['supervisor_PID']),'-o','pid=,etime=,time=,rss=,state=,command='],capture_output=True,text=True)
            supervisor_live = sp.returncode == 0 and str(HERE/'supervise_first19_once.py') in sp.stdout and '--supervise' in sp.stdout
        value = dict(base, phase='numerical_complete_collection_pending' if terminal and terminal['exit_code'] == 0 else records[-1]['stage'] if records else 'source_admission',
            wall_seconds=(now-datetime.datetime.fromisoformat(dispatch['started'])).total_seconds(),
            numeric_started=first['at'] if first else None,
            numeric_wall_seconds=(now-datetime.datetime.fromisoformat(first['at'])).total_seconds() if first else None,
            completed_scopes=[row['stage'] for row in records if row['progress'].get('event')=='scope_end'],
            latest_progress=records[-1] if records else None,
            process=dict(pid=dispatch['PID'],command_matches=live,returncode=result.returncode,output=result.stdout.strip()),
            collection_process=collection_process,supervisor_confirmed_live=supervisor_live,
            CPU_growth_not_sufficient_as_numeric_progress=True)
        value['component_reporting'] = component_reporting_inventory(seq, value['latest_progress'], original_rows[seq])
        if terminal and terminal['exit_code'] != 0:
            value.update(terminal=ref(terminal_path),state='failed_preserved_no_retry')
            report['failed'].append(value)
        elif collection and collection['exit_code'] != 0:
            value.update(collection_terminal=ref(collection_path),state='collection_failed_preserved_no_retry')
            report['failed'].append(value)
        elif supervision and supervision['state'] != 'collected_original_five_scopes':
            value.update(supervision_result=ref(supervision_path),state=supervision['state'])
            report['failed'].append(value)
        elif live or collection_live or (terminal and supervisor_live):
            report['active'].append(value)
        else:
            value['state'] = 'process_missing_terminal_unknown_no_retry'
            report['unresolved_attempts'].append(value)
    report['completed'].sort(key=lambda item: item['sequence_id'])
    done = {item['sequence_id'] for item in report['completed']}
    assert len(done) == len(report['completed'])
    report['completed_five_scope_sequences'] = len(done)
    report['five_scope_events'] = sum(item['events'] for item in report['completed'])
    report['remaining_five_scope_sequence_ids'] = [seq for seq in report['remaining_five_scope_sequence_ids'] if seq not in done]
    assert len(report['remaining_five_scope_sequence_ids']) + len(done) == 46
    assert report['complete_six_scope_sequence_ids'] == ['0087']
    if (HERE/'plan.json').exists(): report['batch_plans'].append(ref(HERE/'plan.json'))
    if (HERE/'batch-completion.json').exists(): report['batch_completions'].append(ref(HERE/'batch-completion.json'))
    stamp = now.strftime('%Y%m%dT%H%M%S%f')
    output = T / ('five-scope-progress-'+stamp+'.json')
    write(output, report)
    pointer = T/'latest-five-scope-progress.json'
    write(HERE/('pointer-before-'+stamp+'.json'),json.loads(pointer.read_bytes()))
    temporary = HERE/('pointer-new-'+stamp+'.json')
    write(temporary,ref(output)); temporary.replace(pointer)
    print(json.dumps(dict(report=ref(output),completed_five_scope_sequences=len(done),
        complete_six_scope_sequences=report['complete_six_scope_sequence_ids'],
        active=[dict(sequence_id=item['sequence_id'],phase=item['phase'],wall_seconds=item['wall_seconds'],
            latest_progress=item['latest_progress']) for item in report['active']],
        failed=report['failed'],unresolved=report['unresolved_attempts'])))

if __name__=='__main__': main()
