"""Read the 272 committed audits and capacity trajectory without replay."""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
DB = Path('/Volumes/Data/test/recover-before-fuse/V2V-unit5-failed-partial-readonly-analysis-20261028T1350/original-committed-state.sqlite')
DB_SHA = 'ea9429baf9e8c48f21ff4599d6de141ebd92a4846d3a87a74704b2badf583666'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out = HERE / 'committed-capacity-trajectory.json'
    assert not out.exists() and sha(DB) == DB_SHA
    db = sqlite3.connect(DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    timeline = []
    previous_total = previous_archive = 0
    try:
        for ordinal, blob in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
            assert ordinal == len(timeline)
            audit = json.loads(blob)
            live = sum(c['prefix_nodes'] for c in audit['components'])
            total = audit['total_prefix_nodes']
            archive = total - live
            assert 0 <= previous_total <= total <= 1_000_000
            assert previous_archive <= archive
            mergers = [dict(component=c['component'], predecessors=c['predecessors'], nodes=c['nodes'],
                            prefix_nodes=c['prefix_nodes']) for c in audit['components'] if c['merge_restart']]
            timeline.append(dict(ordinal=ordinal, event_id=audit['event_id'], prefixes=total,
                                 live_prefixes=live, archived_prefixes=archive,
                                 prefix_increment=total - previous_total, archive_increment=archive - previous_archive,
                                 frontier=audit['total_frontier'], member_rows=audit['member_rows'],
                                 observations=audit['observation_count'], search_steps=audit['search_steps'],
                                 merges=mergers))
            previous_total, previous_archive = total, archive
        assert len(timeline) == 272 and timeline[-1]['prefixes'] == 970694
        actual_prefixes = sum(db.execute('SELECT count(*) FROM pc%d_prefixes' % c).fetchone()[0]
                              for c, in db.execute('SELECT component FROM component_catalog'))
        assert actual_prefixes == timeline[-1]['prefixes']
        assert timeline[-1]['archived_prefixes'] == 935361 and timeline[-1]['live_prefixes'] == 35333
        peaks = sorted(timeline, key=lambda row: row['prefix_increment'], reverse=True)[:10]
        report = dict(at=datetime.datetime.now().astimezone().isoformat(), database_path=str(DB), database_sha256=DB_SHA,
                      committed_events=len(timeline), prefix_limit=1000000, frontier_limit=65536,
                      last_committed=timeline[-1], final_archived_fraction=935361/970694,
                      total_prefix_growth_in_merge_events=sum(row['prefix_increment'] for row in timeline if row['merges']),
                      total_prefix_growth_in_nonmerge_events=sum(row['prefix_increment'] for row in timeline if not row['merges']),
                      merge_event_count=sum(bool(row['merges']) for row in timeline),
                      top_ten_committed_increments=peaks, timeline=timeline,
                      first_90_percent_ordinal=next((row['ordinal'] for row in timeline if row['prefixes'] >= 900000), None),
                      scope='Already committed production audit fields, not independent numeric validation or failed-transaction counters',
                      failed_event_replayed=False, source_modified=False, numeric_acceptance=False,
                      budget_semantics_changed=False)
    finally:
        db.close()
    assert sha(DB) == DB_SHA
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(dict(path=str(out), sha256=sha(out), committed_events=272,
                         merge_events=report['merge_event_count'],
                         growth_on_merge_events=report['total_prefix_growth_in_merge_events'],
                         final_archived_fraction=report['final_archived_fraction'])))


if __name__ == '__main__':
    main()
