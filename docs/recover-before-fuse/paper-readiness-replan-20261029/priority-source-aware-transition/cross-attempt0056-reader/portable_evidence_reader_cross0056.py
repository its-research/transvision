"""Read preserved teacher evidence through explicit, immutable path bindings.

Source paths remain identifiers inside the original JSON bytes. They are never
opened on the consuming host. Only catalogued ordinary files below the supplied
bundle root may be read. This reader checks evidence; it cannot start training.
"""
from pathlib import Path, PurePosixPath
from collections import Counter
from types import SimpleNamespace
import argparse
import ast
import copy
import hashlib
import json
import math
import sys

KIND = 'teacher3407_portable_preserved_evidence_catalog_v1'
PINS = {
    'mixed_predicates': '0e0f1afb573915cf27d0114bd416fea9b1aae02601498a7daac149a635fff9cf',
    'six_predicates': '7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75',
    'five_predicates': 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26',
    'original_five': '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377',
    'source_pins': 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa',
    'scope_request': 'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7',
    'schema': 'f7d9834d8011feedb1bd5989f095412b24d1fd41587e7a7278243d9f2ca06069',
    'cache': '0b67b70a7704324435aa8aa525a1cae6537c060cc3ed05082ca9d4865eee652b',
    'lineage': 'b884ce670d1c2ebf90a4804e4283c32bab5bf39d7a8857b8811c219eca3eb74c',
    'restored_manifest': '22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9',
    'restored_driver': '300276af188ba8d0e2647ab09d0be67920915740fd22a08baee3deb48b9e2dfd',
    'a100_manifest': 'af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4',
    'a100_driver': '9e54e2288ddf5148ae8cf8008e3f90c891332e5a6ccc2d83f74fb8412c4feab3',
    'target_join': '19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28',
}
ORDER = ('runtime_raw_cache203_context', 'structure', 'causal', 'fresh_state', 'action')
PILOT_SHA = '847434e5a536acb54646a132c61338625f4b72665f34e2422203ddcf34ca0762'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ordinary(path):
    p = Path(path).absolute()
    require(not any(q.is_symlink() for q in (p, *p.parents)), 'symlink forbidden')
    return p


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def decode(raw):
    def invalid(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)


class Evidence:
    def __init__(self, root, catalog_sha):
        require(not sys.flags.optimize, 'assertions must remain enabled')
        self.root = ordinary(root)
        require(self.root.is_dir(), 'bundle root missing')
        raw = ordinary(self.root/'catalog.json').read_bytes()
        require(sha(raw) == catalog_sha, 'catalog SHA mismatch')
        self.catalog_sha = catalog_sha
        self.catalog = decode(raw)
        require(self.catalog['kind'] == KIND, 'catalog kind')
        self.records = {}
        destinations = set()
        for r in self.catalog['files']:
            require(set(r) == {'source_path', 'relative_path', 'bytes', 'sha256'}, 'catalog record fields')
            source, rel = r['source_path'], r['relative_path']
            require(isinstance(source, str) and source.startswith('/') and '\0' not in source, 'source identity')
            require(source not in self.records, 'duplicate source identity')
            p = PurePosixPath(rel)
            require(isinstance(rel, str) and str(p) == rel and not p.is_absolute()
                    and rel not in ('', '.') and '..' not in p.parts and '\\' not in rel, 'unsafe relative path')
            require(rel not in destinations, 'duplicate destination')
            destinations.add(rel)
            require(type(r['bytes']) is int and r['bytes'] >= 0, 'invalid byte size')
            require(isinstance(r['sha256'], str) and len(r['sha256']) == 64
                    and all(c in '0123456789abcdef' for c in r['sha256']), 'invalid SHA')
            self.records[source] = r
        self.reads = set()

    def ref(self, source):
        require(source in self.records, 'unmapped source identity: ' + str(source))
        r = self.records[source]
        return dict(path=source, bytes=r['bytes'], sha256=r['sha256'])

    def raw(self, record):
        source = record['path']
        r = self.ref(source)
        require(record['sha256'] == r['sha256'], 'reference SHA differs')
        if 'bytes' in record:
            require(type(record['bytes']) is int and record['bytes'] == r['bytes'], 'reference size differs')
        path = ordinary(self.root/self.records[source]['relative_path'])
        require(path.is_file() and path.stat().st_size == r['bytes'], 'mapped file size differs')
        raw = path.read_bytes()
        require(len(raw) == r['bytes'] and sha(raw) == r['sha256'], 'mapped file SHA differs')
        self.reads.add(source)
        return raw

    def json(self, record):
        return decode(self.raw(record))

    def named(self, name, json_value=True):
        r = self.catalog['roots'][name]
        if name in PINS:
            require(r['sha256'] == PINS[name], 'frozen root changed: ' + name)
        return self.json(r) if json_value else self.raw(r)

    def recheck(self):
        require(sha((self.root/'catalog.json').read_bytes()) == self.catalog_sha, 'catalog changed during read')
        for source in sorted(self.reads):
            self.raw(self.ref(source))


def predicates(raw, functions, constants=(), namespace=None):
    """Load only named pure predicates from already SHA-bound source bytes."""
    tree = ast.parse(raw)
    nodes = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    ns = dict(namespace or {})
    for name in constants:
        matches = [n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        require(len(matches) == 1, 'missing literal constant: ' + name)
        ns[name] = ast.literal_eval(matches[0])
    selected = [nodes[n] for n in functions]
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                 '<SHA-bound-pure-evidence-predicates>', 'exec'), ns)
    return SimpleNamespace(**ns), {n.name: sha(ast.dump(n, include_attributes=False).encode()) for n in selected}


def target_predicate(evidence, protocol, records):
    prefix = {'restored112_payload_cache': 'restored', 'a100_payload_cache': 'a100'}[protocol]
    data = evidence.named(prefix+'_manifest')
    driver = evidence.named(prefix+'_driver', False)
    mod, _ = predicates(driver, [], ('ENTRY_SHA', 'ORIGINAL_ENTRY_SHA', 'ORIGINAL_MANIFEST_SHA', 'READER_SHA'),
                        dict(OLD=data['old_source_task'], NEW=data['collection_task']))
    raw = evidence.named('target_join', False)
    helpers, _ = predicates(raw, ['canonical', 'finite_nonnegative'], ('PINS', 'FACTOR_ENTRY_SHA'),
                            dict(json=json, math=math))
    original = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'join')
    isloop = lambda n: isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == 'reports'
    i = next(i for i, n in enumerate(original.body) if isloop(n))
    loop = original.body[i]
    require(sum(isinstance(n, ast.Assert) for n in ast.walk(loop)) == 30, 'original target assertion count')
    derived = copy.deepcopy(original)
    derived.body = derived.body[:i+1]
    derived.body[0] = ast.parse('assert len(data["rows"]) == 46 and 0 < len(reports) <= 46').body[0]
    derived.body += ast.parse('return {"sequences": sorted(seen), "labels": labels, "reference": reference}').body
    require(ast.dump(loop, include_attributes=False) == ast.dump(derived.body[i], include_attributes=False), 'target assertions altered')
    factor_rows = evidence.catalog['expected_factor_rows']
    require(sum(factor_rows.values()) == 223355 and len(factor_rows) == 46, 'factor coverage')
    ns = dict(vars(mod), **{k:v for k,v in vars(helpers).items() if k != '__builtins__'},
              hashlib=hashlib, EXPECTED_FACTOR_ROWS=factor_rows)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[])), '<original-target-loop>', 'exec'), ns)
    reports = [evidence.json(r) for r in records]
    value = ns['join'](reports, data, PINS[prefix+'_manifest'])
    return value, sha(ast.dump(loop, include_attributes=False).encode())


def transport_evidence(e, record):
    """Retain the original source-aware collector predicates using mapped IDs."""
    proof_ref = dict(path=record['collection_receipt_path'], sha256=record['collection_receipt_sha256'])
    proof = e.json(proof_ref)
    sid, protocol = record['sequence_id'], record['protocol']
    if protocol == 'restored112_payload_cache':
        require(sid == proof['sequence'] == '0087' and proof['all_output_bytes_SHA_read_back'] is True
                and proof['container_exit_code'] == 0, 'original0087 terminal readback')
        require(proof['source_proof']['manifest_sha256'] == PINS['restored_manifest']
                and proof['all_original_per_report_checks']['checked_sequences'] == [sid], 'original0087 verifier')
        source = str(PurePosixPath(proof_ref['path']).parent/'all-output-SHA-readback.json')
        transport = e.json(e.ref(source))
        require(transport['all_remote_local_SHA_equal'] is True, 'original0087 transport')
        item = transport['files']['output/independent-targets.json']
        require(item['sha256'] == record['sha256'] and record['path'] == str(
            PurePosixPath(proof_ref['path']).parent/'readback/output/independent-targets.json'), 'original0087 target binding')
    else:
        require(protocol == 'a100_payload_cache', 'stopped or unknown verifier source forbidden')
        require(proof['kind'] == 'teacher3407_3090_payload_cache_remaining45_terminal_collection_v1'
                and proof['all_downloaded_SHA_read_back'] is True
                and proof['task_status_snapshot'] == 'completed', 'new45 completed full readback required')
        require(proof['manifest_sha256'] == PINS['a100_manifest'], 'new45 manifest')
        require(proof['task_source_sha256'] == '5d5d7a0805dcaddd8dbb78107fb4d980bcc1fc606fdc3bcbc59555b0444d4da2'
                and proof['source_overlay_sha256'] == '6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229', 'new45 entry/overlay')
        admitted = e.json(dict(path=proof['submission_path'], sha256=proof['submission_sha256']))
        require(admitted['task_id'] == proof['task_id'] and admitted['source_sha256'] == proof['task_source_sha256']
                and admitted['overlay_sha256'] == proof['source_overlay_sha256'], 'new45 actual submission')
        require(admitted['manifest_sha256'] == PINS['a100_manifest']
                and admitted['reuse0087_original_report_SHA'] == 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3', 'new45 unchanged0087')
        ids = proof['available_registered_sequences']
        require(len(ids) == len(set(ids)) == 45 and sid in ids and '0087' not in ids, 'new45 exact coverage')
        require(proof['orchestration']['errors'] == [] and proof['orchestration']['completed_report_count'] == 45, 'new45 orchestration terminal')
        execution = proof['source_execution_contract']
        require(execution['task_id'] == proof['task_id'] and execution['input_manifest_sha256'] == PINS['a100_manifest']
                and execution['candidate_overlay_SHA'] == proof['source_overlay_sha256']
                and execution['reused_report_SHA'] == admitted['reuse0087_original_report_SHA'], 'new45 execution source')
        item = proof['downloaded_artifacts']['independent-targets-'+sid]
        require(item['sha256'] == record['sha256'] and item['path'] == record['path'], 'new45 target identity')
        run = e.json(proof['downloaded_artifacts']['execution-'+sid])
        require(run['sequence'] == sid and run['failure'] is None, 'new45 sequence terminal')
    return e.json(record)


RECEIPT_SHA = 'f00e0ee953f7effdeabd33d3ec57dcf1534a47f11f1523ef055ba265ec799d64'
COLLECTOR_SHA = '9bc06fe960e216b6a0a138cf683b2f66d7a1f38e5c4d62817e8d0df24a2db46f'
RELEASE_SHA = 'cdfd5c1d3e0ba739bf52972277b7a24016843788649e70e9720bd5d34a19e7b0'

def read0056(receipt_ref, context, read, raw):
    require(receipt_ref['sha256']==RECEIPT_SHA, 'only admitted actual0056 receipt')
    receipt = read(receipt_ref)
    require(receipt['kind']=='teacher3407_0056_cross_attempt_five_scope_readback_v1', 'receipt kind')
    require(context['sequence']['sequence_id']==receipt['sequence_id']=='0056', 'sequence')
    require(receipt['original_source_task']==context['sequence']['source_task']=='832a23d19dec4ddab3aa07963e5f6b27', 'producer')
    require(receipt['archive']==context['archive'], 'archive')
    require(all(receipt['database'][k]==context['sequence']['database'][k] for k in ('bytes','sha256')), 'database')
    require(receipt['events']==context['sequence']['expected_events']==188, 'events')
    require(receipt['original_semantic_ATOL_RTOL']==[1e-8,1e-8], 'tolerances')
    require(receipt['all_five_numeric_checks_completed_and_read_back'] and receipt['original_scope_headers_unchanged'], 'five checks')
    require(receipt['cross_attempt_report_join'] and not receipt['target_trajectory_factor_joined'], 'explicit cross-attempt scope')
    require(not receipt['full46_teacher_admitted'] and not receipt['priority_training_admitted'], 'cohort scope')
    require(receipt['collector']['sha256']==COLLECTOR_SHA, 'collector')
    raw(receipt['collector'])
    completion, terminal = read(receipt['completion']), read(receipt['process_exit'])
    require(completion['release']['sha256']==RELEASE_SHA, 'release')
    read(completion['release'])
    require(terminal['exit_code']==0 and terminal['signal'] is None, 'terminal')
    require(completion['database']==receipt['database'] and completion['original_source_task']==receipt['original_source_task'], 'execution inputs')
    require(completion['sources']==context['sources'], 'frozen source identities')
    for record in completion['sources'].values():
        raw(record)
    require(completion['all_five_report_values_passed'] and completion['executed_scopes']==['fresh_state','action'], 'execution scopes')
    require(set(receipt['reused_original_reports'])==set(ORDER[:3]) and set(receipt['new_scope_reports'])==set(ORDER[3:]), 'report partition')
    require(completion['reused_original_reports']==receipt['reused_original_reports'], 'old report identities')
    for record in receipt['complete_attempt_files']:
        raw(record)
    reports = dict(receipt['reused_original_reports'],**receipt['new_scope_reports'])
    values = {name:read(reports[name]) for name in ORDER}
    for name in ORDER[3:]:
        require(completion['stages'][name]['report']==reports[name], 'new report identity')
    return values, reports

def five_evidence(e, row, joined, data, context):
    if row["five_scope_receipt"]["sha256"] == RECEIPT_SHA:
        require(row["five_scope_receipt"] == joined["five_scope_receipt"], "five-scope receipt identity")
        require(row["sequence_id"] == context["sequence"]["sequence_id"], "five row sequence")
        require(row["source_task"] == context["sequence"]["source_task"], "five row producer")
        values, refs = read0056(row["five_scope_receipt"], context, e.json, e.raw)
        require(refs == joined["original_five_reports"], "original five report refs")
        return values
    receipt = e.json(row['five_scope_receipt'])
    require(row['five_scope_receipt'] == joined['five_scope_receipt'], 'five-scope receipt identity')
    sid = row['sequence_id']
    require(receipt['sequence_id'] == sid and receipt['original_source_task'] == row['source_task'], 'five source identity')
    require(receipt['original_archive'] == context['archive'], 'five archive identity')
    database = context['sequence']['database']
    require(all(receipt['original_database'][k] == database[k] for k in ('bytes', 'sha256')), 'five database identity')
    require(receipt['original_semantic_ATOL_RTOL'] == [1e-8, 1e-8], 'five tolerances')
    require(receipt['original_report_headers_unchanged'] is True
            and receipt['full46_teacher_admitted'] is receipt['priority_training_admitted'] is False, 'five report scope')
    pilot = sid == '0087'
    require(receipt['kind'] == ('teacher3407_single_sequence_five_scope_complete_readback_v1' if pilot
        else 'teacher3407_remaining_sequence_five_scope_complete_readback_v1'), 'five receipt kind')
    entry = PINS['original_five'] if pilot else PINS['five_predicates']
    collector = '56b920b167c072ece2f76a56fdef88c560cf3792b5e1eb532a8721bb66af56ad' if pilot else '9881811dad18c5d2b005702a32fe5ff59eea1977fe41bea1bdc7cedc6576c329'
    require(receipt['entry']['sha256'] == entry and receipt['collector']['sha256'] == collector, 'five execution sources')
    e.raw(receipt['entry']); e.raw(receipt['collector'])
    require(receipt.get('five_scopes_completed_in_original_order', receipt.get('all_five_numeric_checks_completed_and_read_back')) is True, 'five completion')
    completed, terminal = e.json(receipt['completion']), e.json(receipt['process_exit'])
    require(terminal['exit_code'] == 0 and terminal['entry'] == receipt['entry'], 'five terminal')
    e.raw(terminal['stdout'])
    require(completed['entry'] == receipt['entry'] and completed['sequence_id'] == sid
            and completed['events'] == row['events'] and completed['all_five_numeric_checks_passed'] is True, 'five completed identity')
    require(completed['kind'] == ('teacher3407_original_five_scope_single_sequence_execution_v1' if pilot
        else 'teacher3407_remaining_sequence_five_scopes_execution_v1'), 'five execution kind')
    require(completed['scope_order'] == list(ORDER) and tuple(completed['stages']) == ORDER, 'five original order')
    require(completed['original_source_task'] == row['source_task'] and completed['sources'] == context['sources'], 'five actual sources')
    require(completed['input_archive'] == receipt['original_archive'] and completed['database'] == receipt['original_database'], 'five original inputs')
    for key in ('source_headers_rewritten', 'full46_teacher_admitted', 'priority_training_admitted', 'automatic_retry'):
        require(completed[key] is False, 'five execution scope: ' + key)
    start = e.json(completed['attempt_start'])
    require(start['entry'] == receipt['entry'] and start['sources'] == context['sources'], 'five attempt identity')
    require(start['scope'] == list(ORDER) and start['numeric_tolerances'] == [1e-8, 1e-8], 'five original attempt scope')
    require(start['target_trajectory_rerun'] is start['automatic_retry'] is False, 'five no inferred rerun')
    require(not start.get('live_task_mutations', start.get('remote_task_mutations')), 'five no task mutations')
    source, cache = e.json(completed['source_readback']), e.json(completed['cache_readback'])
    require(source['archive'] == receipt['original_archive'] and source['database'] == receipt['original_database'], 'full-byte source receipt')
    require(source['members'] == {r['path']:r for r in context['row']['storage']['members']}
            and source['original_metadata_and_all_database_bytes_unchanged'] is True, 'all original member readback')
    require(cache['binding'] == context['cache']['cache_constructor_binding']
            and cache['all_sequence_cache_member_bytes_read_back'] is True, 'raw cache readback')
    require(cache.get('original_frame_per_read_SHA_checks_retained', cache.get('original_cache_frame_per_read_SHA_checks_retained')) is True, 'cache frame checks')
    require(cache['original_constructor_inputs'] == context['cache']['constructor_read_files'], 'cache constructor identity')
    members = {r['path']:r for r in e.json(context['cache']['cache_member_inventory'])['members']}
    records = cache['raw_sequence_members']
    require(len(records) == len({r['path'] for r in records}) == cache['raw_member_count'] > 0, 'cache member identities')
    require(sum(r['bytes'] for r in records) == cache['raw_member_bytes'], 'cache member bytes')
    for r in records:
        require(r == {k:members[r['path']][k] for k in ('path', 'bytes', 'sha256')}, 'cache original member binding')
    refs = {n:completed['stages'][n]['report'] for n in ORDER}
    require(refs == joined['original_five_reports'], 'original five report refs')
    files = receipt['complete_attempt_files']
    require(len(files) == len({r['path'] for r in files}), 'duplicate five evidence file')
    by_path = {r['path']:r for r in files}
    for r in [receipt['completion'], receipt['process_exit'], completed['source_readback'], completed['cache_readback'],
              completed['attempt_start'], completed['progress'], completed['database'], *refs.values()]:
        require(by_path[r['path']] == r, 'missing full-readback evidence')
    for r in files:
        if r != completed['database']:
            e.raw(r)
    # The database receipt is bound above. Its multi-GB contents are deliberately
    # not part of this evidence-only bundle, and no new DB scan is claimed.
    return {name:e.json(r) for name,r in refs.items()}


def verify(root, catalog_sha, complete=False):
    e = Evidence(root, catalog_sha)
    mixed, ast_hashes = predicates(e.named('mixed_predicates', False),
        ['validate_main', 'require_coverage', 'bind_group', 'require_target_protocols'],
        ('MAIN_FLAGS', 'PINS', 'PREREQUISITE_SHA'), dict(require=require, Counter=Counter))
    original, _ = predicates(e.named('original_five', False), [], ('TRAJECTORY_FLAGS', 'ORDER'))
    five, five_ast = predicates(e.named('five_predicates', False), ['validate'], namespace=dict(original=original))
    six, six_ast = predicates(e.named('six_predicates', False), ['sequence_context', 'cross_scope'],
        namespace=dict(original=original, remaining=five))
    prerequisite = e.named('input_evidence')
    require(prerequisite['kind'] == 'mixed_teacher_preserved_groups_six_scope_evidence_prerequisite_v2', 'input evidence kind')
    require(prerequisite['entry']['sha256'] == PINS['mixed_predicates'], 'input evidence execution source')
    if not complete:
        require(e.catalog['roots']['input_evidence']['sha256'] == PILOT_SHA, 'pilot is fixed to real0087')
    require(prerequisite['pilot_only'] is (not complete) and prerequisite['complete46_input_evidence_joined'] is complete, 'pilot/full coverage boundary')
    for key in ('priority_training_admitted', 'training_manifest_created', 'legacy_receipts_fabricated',
                'report_headers_rewritten', 'combined_executed_source_map_created', 'groups_reexported'):
        require(prerequisite[key] is False, 'input evidence scope: ' + key)
    pins = e.named('source_pins')
    require(prerequisite['source_pins'] == e.catalog['roots']['source_pins'], 'source pins binding')
    data = e.json(pins['inputs']['manifest'])
    roles, audit = e.json(prerequisite['actual_source_roles']), e.json(prerequisite['original_consumer_audit'])
    require(prerequisite['actual_source_roles']['sha256'] == '94f31a2ecd83686e976411a1db29c8b775bafafe73615cdf2a1769602fc93569', 'source roles')
    require(prerequisite['original_consumer_audit']['sha256'] == 'f3db0c83d808c2631c7260a8b88d523e48b1e382cdf9625e87ac2533af617c83', 'original contract')
    require(roles['input_manifest'] == pins['inputs']['manifest'], 'actual producer manifest')
    maps = data['source_bindings']['expected_runtime_sources_by_producer']
    require(prerequisite['actual_producer_sources'] == maps and set(roles['actual_runtime_source_files']) == set(maps), 'separate producer maps')
    for task, files in roles['actual_runtime_source_files'].items():
        require(set(files) == set(maps[task]) and len(files) == 130, 'all actual source files')
        for name, record in files.items():
            require(record['sha256'] == maps[task][name], 'actual producer SHA'); e.raw(record)
    assignments = {r['sequence_id']:r['source_task'] for r in data['rows']}
    require(assignments == roles['producer_sequence_assignments']
            and dict(Counter(assignments.values())) == pins['expected']['production_source_counts'], 'producer sequence mapping')
    for r in roles['exact_shared_feature_modules']:
        e.raw(r)
    e.raw(audit['frozen_trainer'])
    lineage = e.named('lineage')
    for r in [*lineage['sources'].values(), *lineage['original_five_scopes'].values()]:
        e.raw(r)
    main, byte = (e.json(audit['reusable_main_lineage'][k]) for k in ('main', 'byte'))
    mixed.validate_main(main, byte, e.json(prerequisite['main_prerequisite']), data, audit)
    proof = e.json(prerequisite['six_scope_evidence'])
    mixed.require_coverage(proof, data, complete)
    require(prerequisite['semantic_ATOL_RTOL'] == [1e-8,1e-8] and prerequisite['factor_ATOL_RTOL'] == [1e-4,1e-4], 'input tolerances')
    rows = prerequisite['sequences']
    require(len(rows) == len({r['sequence_id'] for r in rows}) == proof['sequence_count'], 'input sequence identities')
    require({r['sequence_id'] for r in rows} == {r['sequence_id'] for r in proof['sequences']}, 'input six-scope coverage')
    targets = [r['actual_target_record'] for r in rows]
    mixed.require_target_protocols(targets, complete)
    checks = {}
    reference = None
    for protocol in ('restored112_payload_cache', 'a100_payload_cache'):
        records = [r for r in targets if r['protocol'] == protocol]
        if records:
            value, loop_sha = target_predicate(e, protocol, records)
            require(reference is None or reference == value['reference'], 'common factor reference')
            reference = value['reference']; checks[protocol] = dict(value, original_target_assertions=30, loop_AST_sha256=loop_sha)
    require(reference['per_sequence_rows'] == e.catalog['expected_factor_rows'], 'original per-sequence factor counts')
    scope, schema, cache = e.named('scope_request'), e.named('schema'), e.named('cache')
    request = scope['complete_supplement_request']
    require(request['scope_order'] == list(ORDER) and request['oracles'] == schema['original_oracles'], 'original scope/source order')
    sources = dict(request['oracles'], versioned_structure=schema['versioned_structure'])
    sources.update({'cache_dependency/'+k:v for k,v in cache['sources'].items()})
    sources['independent_root_tree'] = e.catalog['roots']['independent_root_tree']
    require(sources['independent_root_tree']['sha256'] == '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8', 'original tree source')
    for r in sources.values():
        e.raw(r)
    base = dict(request=request, sources=sources, cache=cache)
    actual = {r['sequence_id']:r for r in data['rows']}
    joins = {r['sequence_id']:r for r in proof['sequences']}
    totals = dict(sequences=len(rows), events=0, groups=0, labels=0, factor_rows=0)
    for row in rows:
        sid = row['sequence_id']; joined = joins[sid]
        require(joined['target_record'] == row['actual_target_record'], 'target report identity')
        target = transport_evidence(e, row['actual_target_record'])
        context = six.sequence_context(base, data, reference, sid)
        values = five_evidence(e, row, joined, data, context)
        five.validate(values, context); six.cross_scope(target, values, context, reference)
        candidate = dict(row, groups=row['group_count'])
        mixed.bind_group(candidate, target, joined, actual[sid])
        require(row['groups_path'] == row['groups']['path'] and row['groups_sha256'] == row['groups']['sha256'], 'group file reference')
        serial = e.json(row['serialization_receipt'])
        require(serial['export']['groups_sha256'] == row['groups_sha256'], 'serialization SHA')
        e.raw(row['groups'])
        for key, field in [('events','events'), ('groups','group_count'), ('labels','labels'), ('factor_rows','factors')]:
            totals[key] += row[field]
    require(totals == prerequisite['totals'], 'input totals')
    if complete:
        require(totals == {k:v for k,v in pins['expected'].items() if k != 'production_source_counts'}, 'full46 totals')
    e.recheck()
    return dict(kind='teacher3407_portable_evidence_readback_v1', catalog_sha256=catalog_sha,
        totals=totals, pure_predicate_AST_sha256=dict(ast_hashes, **five_ast, **six_ast), target_checks=checks,
        source_identities_read=len(e.reads), source_paths_opened=0, original_report_bytes_unchanged=True,
        full46_evidence_read=complete, original_database_bytes_rescanned=False, original_numerical_oracles_reexecuted=False,
        model_executed=False, priority_training_admitted=False, all_original48_consumer_conditions_executed=False,
        remaining_consumer_gates=['Complete full46 target transport and numerical evidence.',
            'Preserve and validate the exporter, trainer source roles and every original applicability condition.',
            'Qualified Linux execution and applicable publication/execution authorization.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--catalog-sha256', required=True)
    parser.add_argument('--complete46', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.catalog_sha256, args.complete46)
    with ordinary(args.output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(totals=result['totals'], priority_training_admitted=False)))
