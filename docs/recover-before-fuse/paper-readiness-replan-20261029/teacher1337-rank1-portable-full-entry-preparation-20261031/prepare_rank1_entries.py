"""Prepare original rank1 first attempts using their actual LOCAL source chain.

No remote, staging, model, numerical, queue, signal, or deletion calls.
"""
from pathlib import Path
import ast, copy, datetime, hashlib, importlib.util, json, re, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
STORAGE = PLAN/'teacher1337-local-rank1-six-lossless-storage-preparation-20261031'
TEMPLATE = PLAN/'teacher1337-unused0062-metadata-description-correction-20261031'
CORRECTED = PLAN/'teacher1337-unused-collector-identity-repair-20261031/sequence0062'
GRANT = PLAN/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json'
SEQUENCES = ['0022', '0035', '0050', '0082']

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def ref(path):
    p = Path(path).resolve()
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))

def checked(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())

def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj

def function(text, name):
    return ast.dump(next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name), include_attributes=False)

def calls(text):
    return [ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'verify_sequence']

WRAPPER = '''
def admit_batch_source(source, terminal, contract, metadata_root):
    """Read only staged proof copies; original absolute paths remain identities."""
    root = Path(metadata_root)
    assert source['sequence'] == contract['sequence_id']
    assert source['seed'] == contract['seed'] == 1337
    assert source['source_task'] == contract['task_id'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert source['events'] == contract['expected_events']
    assert source['expected_factor_rows_not_executed'] == contract['expected_factor_rows']
    assert contract['artifact'] == 'replay-rank1'
    assert terminal['archive_sha256'] == contract['archive_sha256']
    assert terminal['archive_bytes'] == contract['archive_bytes']
    assert source['source_receipt'] == contract['source_receipt_pin']
    assert source['source_receipt']['sha256'] == contract['metadata']['source_terminal']['sha256']
    assert source['source_receipt']['bytes'] == contract['metadata']['source_terminal']['bytes']
    roles = {'local_materialization': terminal['materialization_complete_receipt'],
             'local_source_exit': terminal['actual_exit'],
             'local_registered_members': terminal['original_registered_member_receipt'],
             'local_source_model_index': source['source_model_index']}
    assert roles == contract['source_proof_bindings']
    def load(pin):
        keys = [key for key, value in roles.items() if value == pin]
        assert len(keys) == 1
        spec = contract['metadata'][keys[0]]
        assert spec['bytes'] == pin['bytes'] and spec['sha256'] == pin['sha256']
        rel = Path(spec['name'])
        assert rel.name == spec['name'] and not rel.is_absolute()
        path = root / rel
        assert path.is_file() and not any(x.is_symlink() for x in (path, *path.parents))
        raw = path.read_bytes()
        assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256']
        return json.loads(raw)
    files = admit_source(source, terminal, load)
    assert list(files.values()) == contract['original_files']
    assert source['database'] == contract['original_database']
    return {PurePosixPath(key).name: value for key, value in files.items()}
'''

def portable_admission():
    original = (STORAGE/'local_original_source_admission.py').read_text()
    assert sha(STORAGE/'local_original_source_admission.py') == '1f374079652fae11e8ea33030647f13f5520d57dfa2c01b53e53b61990f6cb42'
    tree = ast.parse(original)
    names = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'NAMES' for t in n.targets))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'admit_source')
    body_before = ast.dump(ast.Module(body=fn.body, type_ignores=[]), include_attributes=False)
    fn.args.args.append(ast.arg(arg='load'))
    assert ast.dump(ast.Module(body=fn.body, type_ignores=[]), include_attributes=False) == body_before
    text = 'from pathlib import Path, PurePosixPath\nimport hashlib,json\n' + ast.unparse(names) + '\n' + ast.unparse(fn) + '\n' + WRAPPER
    compile(text, 'portable-local-admission', 'exec')
    return text

def main():
    assert sha(GRANT) == 'cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
    grant = json.loads(GRANT.read_bytes())
    assert grant['approved'] and grant['actual_human_message'] == '该系列任务全部批准'
    original_admission = module(STORAGE/'local_original_source_admission.py', 'original_local_source')
    corrected = json.loads((CORRECTED/'complete-entry-and-collection-preparation.json').read_bytes())
    old_contract = checked(corrected['contract']); old_stage = checked(corrected['manifest'])
    assert ref(corrected['collector']['path']) == corrected['collector']
    old_collector = Path(corrected['collector']['path']).read_text()
    old_runner = (TEMPLATE/'run_first0062_complete_cache_candidate.py').read_text()
    identity = module(PLAN/'teacher1337-unused-collector-identity-repair-20261031/prepare_repaired_collectors.py', 'identity_gates')
    schedule_path = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json')
    assert sha(schedule_path) == 'e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e'
    schedule = json.loads(schedule_path.read_bytes()); entries = []
    admission_text = portable_admission()
    predecessor = '0004'
    for sid in SEQUENCES:
        dest = HERE/('sequence'+sid); assert not dest.exists(); dest.mkdir()
        base = STORAGE/('sequence'+sid)
        done_path = base/'complete-storage-qualified-followup.json'
        done = json.loads(done_path.read_bytes()); prep = checked(done['source_preparation'])
        terminal = checked(prep['source_receipt'])
        original_admission.admit_source(prep, terminal)
        assert done['all_schema_witness_key_order_and_original_witness_bytes_verified']
        assert done['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and not done['new_numerical_acceptance']
        for path, identity_pin in done['qualified_file_stat_identities'].items():
            st = Path(path).stat()
            assert [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns] == identity_pin
        events = prep['events']; factors = prep['expected_factor_rows_not_executed']
        witnesses = done['witnesses']; tables = done['nonwitness_typed_tables']; decoded = done['compact_bytes']
        slot = next(x for x in grant['slots'] if x['sequence'] == sid)
        assert (slot['events'], slot['factor_rows'], slot['execution_count']) == (events, factors, 1)
        assert not slot['automatic_retry_after_new_failure']
        c = copy.deepcopy(old_contract)
        c.update(kind=f'real_teacher_sequence{sid}_payload_cache_first_numeric_contract_v1', sequence_id=sid,
                 expected_events=events, expected_factor_rows=factors, original_database=prep['database'],
                 original_files=prep['original_files'], artifact='replay-rank1', archive_bytes=terminal['archive_bytes'],
                 archive_sha256=terminal['archive_sha256'], source_receipt_pin=prep['source_receipt'])
        sources = {'source_preparation': Path(done['source_preparation']['path']),
                   'source_terminal': Path(prep['source_receipt']['path']),
                   'storage': base/f'attempt-once/sequence{sid}.compact.sqlite.storage.json',
                   'sealed': Path(done['sealed_readback']['path']),
                   'independent_storage': Path(done['independent_byte_and_typed_table_receipt']['path'])}
        for key, pin in old_contract['metadata'].items():
            source = sources.get(key, TEMPLATE/pin['name'])
            if key not in sources: assert sha(source) == pin['sha256']
            dst = dest/pin['name']; shutil.copyfile(source, dst)
            c['metadata'][key] = dict(name=dst.name, bytes=dst.stat().st_size, sha256=sha(dst))
        proof_bindings = {'local_materialization': terminal['materialization_complete_receipt'],
                          'local_source_exit': terminal['actual_exit'],
                          'local_registered_members': terminal['original_registered_member_receipt'],
                          'local_source_model_index': prep['source_model_index']}
        c['source_proof_bindings'] = proof_bindings
        for key, pin in proof_bindings.items():
            checked(pin); dst = dest/(key+'.json'); shutil.copyfile(pin['path'], dst)
            c['metadata'][key] = dict(name=dst.name, bytes=dst.stat().st_size, sha256=sha(dst))
        def transform(text):
            pins = []
            def protect(match): pins.append(match.group()); return f'__PIN_{len(pins)-1}__'
            text = re.sub(r'\b[0-9a-f]{64}\b', protect, text)
            text = text.replace('0062', sid)
            text = text.replace(f'rbf-original1337-first{sid}-cache-numeric-20261030', f'rbf-original1337-first{sid}-cache-numeric-20261031')
            substitutions = {182:events, 7119:factors, 22854:witnesses, 214:tables, 1706647552:decoded}
            text = re.sub(r'\b(?:182|7119|22854|214|1706647552)\b', lambda m:str(substitutions[int(m.group())]), text)
            for i, pin in enumerate(pins): text = text.replace(f'__PIN_{i}__', pin)
            return text
        names = ['run_first0062_complete_cache_candidate.py', 'preflight_first0062_complete_cache_candidate.py',
                 'control_first0062_once.py', 'check_once_control_and_collection.py', 'check_actual_storage_and_model_source.py']
        for name in names:
            text = transform((TEMPLATE/name).read_text())
            if name.startswith('run_'):
                assert text.count('admit_batch_source(source, source_terminal, contract)') == 1
                text = text.replace('admit_batch_source(source, source_terminal, contract)', "admit_batch_source(source, source_terminal, contract, Path('/job'))")
            elif name.startswith('preflight_'):
                text = text.replace("admit_batch_source(docs['source_preparation'],docs['source_terminal'],contract)", "admit_batch_source(docs['source_preparation'],docs['source_terminal'],contract, P)")
            elif name == 'check_actual_storage_and_model_source.py':
                text = text.replace('m.admit_batch_source(s,t,c)', 'm.admit_batch_source(s,t,c,P)')
            if name.startswith('control_') or name == 'check_once_control_and_collection.py':
                text = re.sub(r'\b19\b', '23', text)
            dst = dest/name.replace('0062',sid); compile(text,str(dst),'exec'); dst.write_text(text)
        collector = transform(old_collector)
        old_nodes = identity.literal_values(identity.source_nodes(collector))
        collector = collector.replace(repr(old_nodes['original_database_sha256']), repr(prep['database']['sha256']))
        collector = collector.replace(repr(old_nodes['compact_database_sha256']), repr(done['compact_SHA']))
        collector = collector.replace('task.artifacts['+repr(old_nodes['artifact'])+']', "task.artifacts['replay-rank1']")
        (dest/f'collect_first{sid}_once.py').write_text(collector)
        admission = dest/'batch_source_admission.py'; admission.write_text(admission_text)
        runner = dest/f'run_first{sid}_complete_cache_candidate.py'
        c['reader_sources']['batch_source_admission.py'] = dict(name=admission.name, bytes=admission.stat().st_size, sha256=sha(admission))
        c['runner'] = dict(name=runner.name, bytes=runner.stat().st_size, sha256=sha(runner))
        c['resources']['expected_decoded_scratch_bytes'] = decoded; c['resources']['scratch_identity_max_bytes'] = decoded
        c['scope'] = f'Original rank1 {sid}: {events}events, {factors}factor rows, unchanged six oracles; actual LOCAL source proof, portable metadata only.'
        chain = c['verification_source_chain']; chain.pop('complete0062_source_storage_proof_SHA')
        chain[f'complete{sid}_source_storage_proof_SHA'] = sha(dest/'independent_storage.json')
        chain['transport_proofs_scope'] = f'Prior0030Mac/0032Linux controls for unchanged reader; {sid} independently verifies all{witnesses} witnesses and{tables} typed tables before numerical checks.'
        c['factor_origin_us'] = schedule['origin_us_by_sequence'][sid]
        selected = [e for e in schedule['events'] if e['sequence_id'] == sid]
        plan_pin = next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'))
        assert sha(plan_pin['path']) == plan_pin['sha256']; original_plan = json.loads(Path(plan_pin['path']).read_bytes())
        assert len(selected) == events
        assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest() == original_plan['events_sha256']
        cp = dest/f'first{sid}-complete-cache-candidate-contract.json'; save(cp,c)
        files = []
        for item in old_stage['files']:
            if not item['name'].startswith('runtime/'): continue
            src = admission if item['name'].endswith('batch_source_admission.py') else Path(item['source'])
            files.append(dict(source=str(src), name=item['name'], bytes=src.stat().st_size, sha256=sha(src)))
        for src in [runner,cp,dest/f'preflight_first{sid}_complete_cache_candidate.py']+[dest/v['name'] for v in c['metadata'].values()]:
            files.append(dict(source=str(src),name=src.name,bytes=src.stat().st_size,sha256=sha(src)))
        gz = base/f'attempt-once/sequence{sid}.compact.sqlite.gz'
        assert gz.stat().st_size == done['stored_bytes'] and sha(gz) == done['stored_SHA']
        files.append(dict(source=str(gz),name='sample/sequence-0.compact.sqlite.gz',bytes=done['stored_bytes'],sha256=done['stored_SHA']))
        for name in ['plan.json','receipt.json']:
            v = next(x for x in prep['original_files'] if Path(x['archive_member']).name == name)
            assert sha(v['path']) == v['sha256']; files.append(dict(source=v['path'],name='sample/'+name,bytes=v['bytes'],sha256=v['sha256']))
        assert len(files) == len({v['name'] for v in files}) == 23
        manifest = copy.deepcopy(old_stage)
        manifest.update(kind=f'teacher1337_{sid}_local_rank1_full_numeric_preparation_only_v1',sequence=sid,
                        total_bytes=sum(v['bytes'] for v in files),files=files,expected_decoded_scratch_bytes=decoded,
                        storage_followup=ref(done_path),source_receipt_format=prep['source_receipt_format'])
        save(dest/'candidate-stage-manifest.json',manifest)
        new = runner.read_text(); assert calls(new) == calls(old_runner)
        restored = new.replace(sid,'0062').replace(str(factors),'7119')
        assert function(restored,'independent_original_factors') == function(old_runner,'independent_original_factors')
        assert function(new,'full_inputs') == function(old_runner,'full_inputs')
        assert function(new,'runtime_contract') == function(old_runner,'runtime_contract')
        # No numeric-body edits: only the source-admission call takes a staged root.
        expected = transform(old_runner).replace('admit_batch_source(source, source_terminal, contract)', "admit_batch_source(source, source_terminal, contract, Path('/job'))")
        assert new == expected
        checks = identity.exercise_actual_identity_gates(collector,c,json.loads((dest/'sealed.json').read_bytes()))
        save(dest/'collector-identity-controls.json',dict(checks=checks,passed=len(checks),actual_statements=True))
        admission_module = module(admission,'portable'+sid)
        assert len(admission_module.admit_batch_source(prep,terminal,c,dest)) == 7
        source = dict(at=datetime.datetime.now().astimezone().isoformat(),sequence=sid,events=events,factor_rows=factors,
                      witnesses=witnesses,typed_tables=tables,decoded_bytes=decoded,stage_bytes=manifest['total_bytes'],stage_files=23,
                      source_template=ref(CORRECTED/'complete-entry-and-collection-preparation.json'),
                      original_admission=ref(STORAGE/'local_original_source_admission.py'),actual_storage_collection=ref(done_path),
                      human_series_authority=ref(GRANT),same_once_slot=slot,serial_predecessor=predecessor,
                      original_source_receipt_format_preserved=True,original_local_admission_function_body_AST_identical=True,
                      original_six_oracle_calls_and_factors_unchanged=True,nonadmission_runner_changes_only_sequence_counts=True,
                      all23_stage_sources_complete_SHA_read=True,source_original_stat_identities_unchanged=True,
                      original_large_file_SHA_proofs_reused_not_new_scan=True,no_new_CPU_RAM_thread_affinity_GPU_limits=True,
                      stage_or_execution_attempts=0,actual_SSH_ClearML_model_numeric_calls=0,full_numeric_acceptance=False)
        save(dest/'source-preparation-only.json',source); entries.append(ref(dest/'source-preparation-only.json'))
        predecessor = sid
        print(json.dumps(dict(sequence=sid,stage_bytes=manifest['total_bytes'],prepared_not_executed=True)),flush=True)
    save(HERE/'prepared-four-entries.json',dict(at=datetime.datetime.now().astimezone().isoformat(),entries=entries,
         software_controls_and_finalization_pending=True,actual_experiment_calls=0))

if __name__ == '__main__': main()
