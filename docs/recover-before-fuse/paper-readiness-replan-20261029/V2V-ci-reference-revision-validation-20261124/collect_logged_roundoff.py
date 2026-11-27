"""Read the registered review and eight rank receipts back independently."""
import json
from collect_revised_coverage import CoverageReader, ROOT, digest, document, save_once


def collect(registration):
    c = CoverageReader()
    job = c.get_task(registration['task'])
    assert digest(job['script']['diff'].encode()) == registration['source_sha256']
    if job['status'] in ('created','queued'): return
    assert job['last_worker'].startswith(('10.100.34.130-5090:', '10.100.34.18-A100:'))
    keys = {a['key'] for a in job['execution'].get('artifacts', [])}
    path = ROOT/'logged-roundoff-readbacks'/job['id']
    path.mkdir(parents=True, exist_ok=True)
    for row in registration['units']:
        n = row['unit']
        key = f'unit{n}-roundoff-review'
        if key not in keys:
            continue
        report, raw = document(c,job,key)
        assert report['reference_sha'] == digest((ROOT/'project-acceptance-reference.json').read_bytes())
        assert (report['unit'], report['workers'], report['database_sha256']) == (n,8,row['database']['sha256'])
        assert report['archive'] == row['archive'] and report['prior_task'] == row['prior_task']
        assert report['prior_sha'] == row['prior_sha']
        ranks = []
        for i in range(8):
            rank, body = document(c,job,f'unit{n}-rank-{i}-result')
            assert digest(body) == report['rank_receipts'][str(i)] and rank['rank'] == i
            ranks.append(rank)
            save_once(path/f'unit{n}-rank-{i}.json',body)
        counts = report['counts']
        assert len({r['pid'] for r in ranks}) == 8
        assert counts == {k:sum(r['counts'][k] for r in ranks) for k in counts}
        assert counts['histories'] == row['histories'] and counts['ci_steps'] == row['steps']
        assert report['prior_nonbitwise_count_reproduced'] == (counts['frozen_archive_nonbitwise'] == row['prior_differing'])
        assert all(counts[k] == 0 for k in ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement'))
        assert report['within_registered_tolerance']
        save_once(path/(key+'.json'),raw)
        print(n,counts['histories'],counts['ci_steps'],'verified' if report['prior_nonbitwise_count_reproduced'] else 'prior bitwise count differs',flush=True)

if __name__=='__main__':
    for reg in ROOT.glob('logged-roundoff-*.json'):
        collect(json.loads(reg.read_bytes()))
