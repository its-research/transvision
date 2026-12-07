"""Independently compare the prototype, baseline, and source database rows."""
from __future__ import annotations

import datetime
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

BASE = Path('/Volumes/Data/test/recover-before-fuse')
DB = BASE / 'V2V-unit5-failed-partial-readonly-analysis-20261028T1350/original-committed-state.sqlite'
OUT = BASE / 'V2V-unit5-committed-path-storage-prototype-20261028T1610'
REPORT = OUT / 'full-readback-report.json'
INDEPENDENT = OUT / 'independent-line-by-line-source-verification.json'
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not INDEPENDENT.exists() and sha(DB) == DB_SHA
    report = json.loads(REPORT.read_bytes())
    archive = OUT / 'shared-context-paths.json.gz'
    baseline = OUT / 'original-namespace-path-rows.ndjson.gz'
    assert sha(archive) == report['shared_archive_sha256']
    assert sha(baseline) == report['baseline_sha256']
    with gzip.open(archive, 'rt') as f:
        saved = json.load(f)
    assert saved['format'] == 'committed_contextual_prefix_paths_v1'
    assert saved['source_db_sha256'] == DB_SHA
    connection = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    counts = {}
    try:
        state252 = json.loads(connection.execute("SELECT v FROM pc252_meta WHERE k='state'").fetchone()[0])
        state256 = json.loads(connection.execute("SELECT v FROM pc256_meta WHERE k='state'").fetchone()[0])
        audit270 = json.loads(connection.execute('SELECT audit FROM events WHERE ordinal=270').fetchone()[0])
        component258 = next(item for item in audit270['components'] if item['component'] == 258)
        ends = {252: state252['output'], 256: state256['output'], 258: component258['fallback_handle']}
        digest = hashlib.sha256()
        with gzip.open(baseline, 'rb') as original:
            for component in (252, 256, 258):
                segments = saved['segments']
                rows = list(segments['all3'])
                if component in (256, 258):
                    rows.extend(segments['components256_258'])
                rows.extend(segments[f'tail{component}'])
                handles = saved['handles_by_component'][str(component)]
                members = [x for x, in connection.execute(
                    'SELECT global_i FROM component_members WHERE component=? ORDER BY local_i', (component,))]
                assert len(rows) == len(handles) and handles[-1] == ends[component]
                for depth, (node, handle) in enumerate(zip(rows, handles)):
                    saved_depth, choice, root, prefix_sha, previous_depth, jump_depths, member = node
                    assert depth == saved_depth
                    parent = None if depth == 0 else handles[depth - 1]
                    previous = None if previous_depth is None else handles[previous_depth]
                    jumps = json.dumps([handles[d] for d in jump_depths], separators=(',', ':'))
                    reconstructed = [component, handle, parent, depth, choice, root, previous, jumps, prefix_sha, member]
                    source = connection.execute(
                        f'SELECT h,parent,depth,choice,root,previous_root,jumps,sha FROM pc{component}_prefixes WHERE h=?',
                        (handle,)).fetchone()
                    assert source is not None
                    source_jumps = source[6].decode() if isinstance(source[6], bytes) else source[6]
                    observed = [component, *source[:6], source_jumps, source[7], None if depth == 0 else members[depth - 1]]
                    line = original.readline()
                    assert line and json.loads(line) == observed == reconstructed
                    digest.update(line)
                counts[str(component)] = len(rows)
            assert original.read(1) == b''
    finally:
        connection.close()
    assert counts == {'252': 33486, '256': 34094, '258': 34229}
    assert digest.hexdigest() == report['source_canonical_rows_sha256']
    assert sha(DB) == DB_SHA and sha(archive) == report['shared_archive_sha256']
    result = {
        'at': datetime.datetime.now().astimezone().isoformat(),
        'scope': 'Only three original committed prefix paths, not a complete tracker database',
        'source_database_sha256': DB_SHA, 'archive_sha256': sha(archive), 'baseline_sha256': sha(baseline),
        'source_report_sha256': sha(REPORT), 'component_counts': counts,
        'rows_compared_directly_to_source_baseline_and_reconstruction': sum(counts.values()),
        'ordered_source_rows_sha256': digest.hexdigest(),
        'original_gzip_bytes': baseline.stat().st_size, 'shared_gzip_bytes': archive.stat().st_size,
        'all_rows_and_member_identifiers_match': True,
        'limitations': ['No failed event replay or full-database compression.',
                        'No weight, state, prediction or audit equivalence established.',
                        'Original logical prefix budget and guard remain unchanged.'],
        'failed_event_replayed': False, 'source_data_modified': False,
        'original_budget_or_tolerance_changed': False, 'scientific_acceptance': False,
    }
    with INDEPENDENT.open('x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'report': str(INDEPENDENT), 'sha256': sha(INDEPENDENT),
                      'rows_verified': sum(counts.values()), 'all_equal': True,
                      'baseline_bytes': baseline.stat().st_size, 'shared_bytes': archive.stat().st_size}))


if __name__ == '__main__':
    main()
