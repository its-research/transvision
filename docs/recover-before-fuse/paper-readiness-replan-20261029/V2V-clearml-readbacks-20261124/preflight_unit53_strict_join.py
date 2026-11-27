"""Exercise the receipt-only part of the actual queued unit 53 join.

The native Linux qualification, final archive readback and SQLite counts are
left to the formal ClearML entry. This preflight produces no coverage record.
"""
import ast
import base64
from functools import lru_cache
import hashlib
import io
import json
import os
import pathlib
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory, NamedTemporaryFile
from types import SimpleNamespace

from collect_verified_coverage import ClearML, digest, encoded, metadata_for
from handoff_independent_units81 import ROOT, artifact_task, routes, verify_case_sources

TID = 'f634e9aaa0944f8ea53e15484446bc7b'
SCRIPT = 'a25e414505b140474ca705b6c1dee20efeb4dc0d1696c92be9d6cdc7e5108b83'
ORIGINAL = 'c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
HISTORY = 'e1a36665840a4ef58a544bdb144cb91b'
ARCHIVE_READER = '67175ab3dbe149a59d77606a8b710e8e'
MANIFEST = 'c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'


def run_nodes(nodes, scope):
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, 'unit53-registered-receipt-preflight', 'exec'), scope)


def source_index(program, spec, constants):
    blob = base64.b64decode(program['RAW_BUNDLE'], validate=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as bundle:
        files = {}
        for item in bundle:
            assert item.isfile() and item.name not in files and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
            raw = bundle.extractfile(item).read()
            assert len(raw) == item.size
            files[item.name] = raw
    by_hash = {digest(b): b for b in files.values()}
    collection = json.loads(by_hash[constants['RECEIPT']])
    joined = json.loads(by_hash[constants['JOIN']])
    assert collection['all_bytes_SHA_readback'] and collection['complete81_independent_join_passed']
    assert joined['full_raw_features_and_prediction_only_contexts_verified'] and len(joined['reports']) == 81
    seen = set()
    matched = []
    for ref in joined['reports']:
        path = Path(ref['path']).relative_to('/Volumes/Data/test/recover-before-fuse')
        assert path.name == 'result.json' and path.parent.parent.name == 'cases'
        relative = str(path.relative_to(path.parents[2]))
        raw = files[str(path)]
        assert collection['files'][relative]['bytes'] == len(raw)
        assert collection['files'][relative]['sha256'] == digest(raw) == ref['sha256']
        report = json.loads(raw)
        key = tuple(report[k] for k in ('seed','sequence_id','delay_us'))
        assert key not in seen and key == tuple(ref[k] for k in ('seed','sequence_id','delay_us'))
        seen.add(key)
        if key == tuple(spec[k] for k in ('seed','sequence_id','delay_us')):
            matched.append((report, ref, relative))
    result, = matched
    return result


def prepare_receipt_checks(source):
    top = ast.parse(source)
    program = {ast.unparse(n.targets[0]): ast.literal_eval(n.value) for n in top.body if isinstance(n, ast.Assign)}
    assert len(program['SPECS']) == 1 and program['SPECS'][0]['unit'] == 53
    original = program['ORIGINAL_JOIN']
    assert digest(original.encode()) == ORIGINAL
    tree = ast.parse(original)
    funcs = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    constants = {ast.unparse(n.targets[0]): ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) in ('ADAPTER','JOIN','RECEIPT','FACTOR_ENTRY','SEMANTIC_ENTRY','KINDS')}
    join, = [n for n in top.body if isinstance(n,ast.FunctionDef) and n.name=='join_available_cases']
    source_loop, = [n for n in join.body if isinstance(n,ast.For) and ast.unparse(n.target)=='spec']
    start, = [i for i,n in enumerate(source_loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='raw_task']
    stop, = [i for i,n in enumerate(source_loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='missing']
    callbacks = {n.name:n for n in ast.walk(source_loop) if isinstance(n, ast.FunctionDef)}
    # Apply the identical path-binding expression present in the registered cross-worker join.
    replacement, = [n.value.value.args[0].value for n in ast.walk(join) if isinstance(n,ast.Assign)
                    and ast.unparse(n.targets[0])=='a.test']
    loop, = [n for n in funcs['join'].body if isinstance(n,ast.For) and ast.unparse(n.target)=='case']
    target, = [n for n in ast.walk(loop) if isinstance(n,ast.Assert) and ast.unparse(n.test)==
               "binding['database_sha256'] == dbsha and pathlib.Path(binding['database']).resolve() == dbpath.resolve()"]
    target.test = ast.parse(replacement, mode='eval').body
    begin, = [i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='raw']
    end, = [i for i,n in enumerate(loop.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='kind']
    subset = loop.body[begin:end+1]
    sql_assert, = [n for n in subset if isinstance(n,ast.Assert) and ast.unparse(n.test)=="factor['potential_entries'] == counts['potentials']"]
    receipt_checks = [n for n in subset if n is not sql_assert]
    return (program, constants, [funcs[k] for k in ('sha','read','key')],
            source_loop.body[start:stop+1], [callbacks['bind_kind'],callbacks['open_case_report']], receipt_checks)


def verify(client):
    task = client.get_task(TID)
    source = task['script']['diff']
    assert digest(source.encode()) == SCRIPT
    program, constants, helpers, select, callbacks, checks = prepare_receipt_checks(source)
    spec, = program['SPECS']
    original, original_ref, file = source_index(program, spec, constants)
    assert (original['events'], original['rows']) == (spec['events'], spec['factor_rows'])

    @lru_cache(None)
    def lookup(tid):
        t = artifact_task(client,tid)
        return SimpleNamespace(id=tid, artifacts={a['key']:a for a in t['execution'].get('artifacts',[])})

    routing = dict(n=53, lookup=lookup, history_task=lookup(HISTORY))
    run_nodes(select,routing)
    selected = routing['routes']
    assert not routing['missing'] and selected == routes(53)
    pins = {k: lookup(t).artifacts[f'unit53-independent-{k}'] for k,t in selected.items()}
    verify_case_sources(client, spec, pins)
    archive_meta = metadata_for(artifact_task(client,ARCHIVE_READER),'unit53-independent-archive-readback')
    archive_body = client.read_artifact(archive_meta)
    assert digest(archive_body)==archive_meta['hash'] and len(archive_body)==archive_meta['content_size']
    archive = json.loads(archive_body)
    with TemporaryDirectory(prefix='unit53-frozen-inputs-') as tmp:
        refs = {}
        for kind, pin in pins.items():
            raw = client.read_artifact(pin)
            assert len(raw)==pin['content_size'] and digest(raw)==pin['hash']
            path = Path(tmp)/(kind+'.json')
            path.write_bytes(raw)
            refs[kind] = dict(task=selected[kind],key=pin['key'],bytes=len(raw),sha256=pin['hash'],path=str(path))
        scope = dict(constants, pathlib=pathlib, Path=Path, hashlib=hashlib, json=json,
                     STRUCTURE_CODE=program['STRUCTURE_CODE'], ORIGINAL_STRUCTURE=program['ORIGINAL_STRUCTURE'],
                     CAUSAL_CODE=program['CAUSAL_CODE'], FRESH_LINUX_CODE=program['FRESH_LINUX_CODE'],
                     FRESH_PINS=program['FRESH_PINS'], FRESH_ROUTE=program['FRESH_ROUTE'], refs=refs,
                     n=53, case={**spec,**refs}, dbsha=archive['database']['sha256'], source=original, srec=original_ref,
                     sequence=spec['sequence_id'], manifest_sha=MANIFEST)
        run_nodes(helpers,scope)
        scope['j'] = SimpleNamespace(SEMANTIC_ENTRY=constants['SEMANTIC_ENTRY'], read=scope['read'])
        run_nodes(callbacks,scope)
        scope.update(require_readout_path=scope['open_case_report'], require_semantic_entry=scope['bind_kind'])
        run_nodes(checks,scope)
        amount = scope['factor']['potential_entries']
        report = dict(unit=53, formal_join_task=TID, formal_join_source_sha256=SCRIPT, frozen_original_sha256=ORIGINAL,
                      source_collection_sha256=constants['RECEIPT'], source_join_sha256=constants['JOIN'],
                      unique_original_cases_verified=81, original_case_file=file, original_source_sha256=original_ref['sha256'],
                      database_sha256=scope['dbsha'], archive_readback_sha256=archive_meta['hash'], archive=spec['archive'],
                      events=original['events'], rows=original['rows'], factor_receipt_potential_entries=amount,
                      receipts={k:{a:v for a,v in p.items() if a!='path'} for k,p in refs.items()},
                      actual_source_selection_matches_handoff=True, receipt_portion_of_frozen_case_assertions_passed=True,
                      pending_native_checks=['complete runtime qualification','production archive and database SHA-256',
                                             'independent SQLite sequence and events/observations/potentials counts',
                                             'strict case and summary registration on ClearML'],
                      formal_join_executed=False, added_formal_units=0)
    return report


def main():
    if not __debug__:
        raise RuntimeError('The frozen receipt preflight requires enabled assertions')
    raw = encoded(verify(ClearML()))
    path = ROOT / 'unit53-strict-join-input-readback.json'
    with NamedTemporaryFile(dir=ROOT) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            assert path.read_bytes() == raw
    assert path.read_bytes() == raw
    print('Unit 53 six live sources match the queued strict join', digest(raw))


if __name__ == '__main__':
    main()

