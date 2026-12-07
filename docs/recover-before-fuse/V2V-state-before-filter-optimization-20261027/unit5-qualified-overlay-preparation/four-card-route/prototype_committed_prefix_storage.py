"""Lossless, scoped storage prototype for three committed prefix paths.

This is not a tracker backend, a capacity-accounting change, or a replay.
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

BASE = Path('/Volumes/Data/test/recover-before-fuse')
HERE = Path(__file__).resolve().parent
DB = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350/original-committed-state.sqlite'
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'
PROOF = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350/two-merge-shared-prefix-structural-lower-bound-20261028.json'
PROOF_SHA = '5503c03e97cc7db8dfec6b9de7b476c17271d000f9186a52ba4784524b825875'
OUT = BASE / 'V2V-unit5-committed-path-storage-prototype-20261028T1610'


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


def normalized(row, handles, member):
    previous = None if row[5] is None else handles[row[5]]
    jumps = [handles[h] for h in json.loads(row[6])]
    return [row[2], row[3], row[4], row[7], previous, jumps, member]


def source_line(component, row, member):
    raw_jumps = row[6].decode() if isinstance(row[6], bytes) else row[6]
    assert canonical(json.loads(raw_jumps)).decode() == raw_jumps
    return canonical([component, row[0], row[1], row[2], row[3], row[4], row[5],
                      raw_jumps, row[7], member]) + b'\n'


def gzip_write(path, data):
    with path.open('xb') as destination:
        with gzip.GzipFile(filename='', mode='wb', fileobj=destination, mtime=0, compresslevel=6) as output:
            output.write(data)


def main():
    assert not OUT.exists() and sha_file(DB) == DB_SHA and sha_file(PROOF) == PROOF_SHA
    prior = json.loads(PROOF.read_bytes())
    assert prior['duplicate_namespace_row_instances_for_these_paths_at_least'] == 61542
    helper_path = HERE / 'inspect_committed_merge_shared_prefix.py'
    spec = importlib.util.spec_from_file_location('committed_prefix_path_reader', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        state252 = json.loads(db.execute("SELECT v FROM pc252_meta WHERE k='state'").fetchone()[0])
        state256 = json.loads(db.execute("SELECT v FROM pc256_meta WHERE k='state'").fetchone()[0])
        audit270 = json.loads(db.execute('SELECT audit FROM events WHERE ordinal=270').fetchone()[0])
        merge258 = next(v for v in audit270['components'] if v['component'] == 258)
        assert (state252['n'], state252['output']) == (33485, 34407)
        assert (state256['n'], state256['output']) == (34093, 34767)
        assert merge258['merge_restart'] and merge258['predecessors'] == [246, 256]
        assert (merge258['nodes'], merge258['fallback_handle']) == (34228, 34228)
        paths = {}
        for component, handle, depth in ((252, 34407, 33485), (256, 34767, 34093), (258, 34228, 34228)):
            rows, handle_depths = helper.chain(db, component, handle, depth)
            members = [i for i, in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (component,))]
            assert len(members) >= depth
            norm = [normalized(rows[d], handle_depths, None if d == 0 else members[d - 1]) for d in range(depth + 1)]
            paths[component] = dict(rows=rows, norm=norm, handles=[rows[d][0] for d in range(depth + 1)], members=members)
        common3, common2 = 29163, 32379
        assert paths[252]['norm'][:common3] == paths[256]['norm'][:common3] == paths[258]['norm'][:common3]
        assert paths[256]['norm'][common3:common2] == paths[258]['norm'][common3:common2]
        assert sum(len(paths[c]['norm']) for c in paths) == 101809

        OUT.mkdir()
        baseline = OUT / 'original-namespace-path-rows.ndjson.gz'
        original = hashlib.sha256()
        source_bytes = 0
        with baseline.open('xb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=6) as output:
                for component in (252, 256, 258):
                    p = paths[component]
                    for d in range(len(p['norm'])):
                        line = source_line(component, p['rows'][d], None if d == 0 else p['members'][d - 1])
                        original.update(line)
                        source_bytes += len(line)
                        output.write(line)
        archive = OUT / 'shared-context-paths.json.gz'
        pack = {
            'format': 'committed_contextual_prefix_paths_v1',
            'source_db_sha256': DB_SHA,
            'segments': {
                'all3': paths[252]['norm'][:common3],
                'components256_258': paths[256]['norm'][common3:common2],
                'tail252': paths[252]['norm'][common3:],
                'tail256': paths[256]['norm'][common2:],
                'tail258': paths[258]['norm'][common2:],
            },
            'handles_by_component': {str(c): paths[c]['handles'] for c in (252, 256, 258)},
        }
        stored = sum(len(v) for v in pack['segments'].values())
        assert stored == 40267 and 101809 - stored == 61542
        gzip_write(archive, canonical(pack))
    finally:
        db.close()
    assert sha_file(DB) == DB_SHA

    # Read both encodings back from disk. The decoder reconstructs the full
    # component-scoped row, including its original local handle references.
    reread_original = hashlib.sha256()
    with gzip.open(baseline, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            reread_original.update(block)
    assert reread_original.hexdigest() == original.hexdigest()
    with gzip.open(archive, 'rb') as stream:
        saved = json.load(stream)
    assert saved['format'] == 'committed_contextual_prefix_paths_v1' and saved['source_db_sha256'] == DB_SHA
    reconstructed = hashlib.sha256()
    restored_counts = {}
    for component in (252, 256, 258):
        segments = saved['segments']
        content = list(segments['all3'])
        if component in (256, 258):
            content.extend(segments['components256_258'])
        content.extend(segments[f'tail{component}'])
        handles = saved['handles_by_component'][str(component)]
        assert len(content) == len(handles)
        for index, node in enumerate(content):
            depth, choice, root, digest, previous_depth, jump_depths, member = node
            assert depth == index
            parent = None if depth == 0 else handles[depth - 1]
            previous = None if previous_depth is None else handles[previous_depth]
            raw_jumps = canonical([handles[d] for d in jump_depths]).decode()
            reconstructed.update(canonical([component, handles[depth], parent, depth, choice, root,
                                            previous, raw_jumps, digest, member]) + b'\n')
        restored_counts[str(component)] = len(content)
    assert reconstructed.hexdigest() == original.hexdigest()
    sizes = {'baseline_gzip_bytes': baseline.stat().st_size, 'shared_gzip_bytes': archive.stat().st_size}
    report = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'Three paths from committed events 267 and 270, not the full database or failed event',
        'source_database_sha256': DB_SHA, 'previous_structural_proof_sha256': PROOF_SHA,
        'source_logical_path_rows': 101809, 'stored_normalized_prefix_objects': stored,
        'same_context_duplicate_path_instances': 61542,
        'original_uncompressed_canonical_bytes': source_bytes,
        'gzip_level_both': 6, **sizes,
        'saved_bytes_for_this_serialization': sizes['baseline_gzip_bytes'] - sizes['shared_gzip_bytes'],
        'baseline_sha256': sha_file(baseline), 'shared_archive_sha256': sha_file(archive),
        'source_canonical_rows_sha256': original.hexdigest(),
        'baseline_decompressed_sha256': reread_original.hexdigest(),
        'independent_decoder_reconstructed_rows_sha256': reconstructed.hexdigest(),
        'all_component_scoped_rows_and_member_ids_exactly_reconstructed': True,
        'restored_counts': restored_counts,
        'limitations': [
            'This is a standalone artifact-format prototype, not a production runtime or full database.',
            'Physical storage savings do not alter the original global logical prefix count or its guard.',
            'Weights, states, factors, predictions, audits and failed-event behavior are not evaluated.',
            'Original data remain in place; no data or source files were removed.',
        ],
        'failed_event_replayed': False, 'budgets_or_tolerances_changed': False,
        'production_runtime_modified': False, 'scientific_acceptance': False,
    }
    with (OUT / 'full-readback-report.json').open('x') as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write('\n')
    print(json.dumps({'output': str(OUT), **sizes, 'saved_bytes': report['saved_bytes_for_this_serialization'],
                      'logical_rows': 101809, 'normalized_objects': stored,
                      'all_source_rows_exactly_reconstructed': True, 'failed_event_replayed': False}))


if __name__ == '__main__':
    main()
