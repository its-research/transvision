"""Bind the eight independent rank receipts to the registered reference and archive."""
import json
from prepare_control_census import ROOT, digest, encoded, save_once, metadata_for
from collect_revised_unit_receipts import FLAGS


def review(n, revision):
    directory = ROOT/'roundoff-216-readbacks'
    def checked(path, sha):
        raw = path.read_bytes()
        assert digest(raw) == sha
        return json.loads(raw)
    terminal = json.loads((directory/'terminal.json').read_bytes())
    ref, = [item for item in terminal['units'] if item['unit'] == n]
    path = directory/f'unit{n}'/'roundoff-review.json'
    r = checked(path, ref['sha256'])
    assert r['unit'] == n and r['reference_sha'] == revision and r['within_registered_tolerance']
    assert r['prior_nonbitwise_count_reproduced'] and r['workers'] == 8
    assert checked(directory/'stage.json', r['stage_sha'])['decision_sha'] == revision
    for i in range(8):
        checked(path.parent/f'rank-{i}-result.json', r['rank_receipts'][str(i)])
    return r, ref['sha256']


def joined53(c, revision):
    r, sha = review(53, revision)
    root = ROOT.parent/'V2V-clearml-readbacks-20261124'
    old = json.loads((root/'coverage-since-historical-69.json').read_bytes())
    row, = [v for v in old['newly_joined'] if v['unit'] == 53]
    def receipt(ref):
        raw = (root/row['join']/(ref['key']+'.json')).read_bytes()
        meta = metadata_for(c.get_task(ref['task']),ref['key'])
        assert digest(raw) == meta['hash'] == ref['sha256'] and len(raw) == ref['bytes'] == meta['content_size']
        return json.loads(raw)
    proof = receipt(row['proof'])
    assert proof['database_sha256'] == r['database_sha256'] and proof['producer'] == r['archive']['task']
    assert proof['archive'] == {k:r['archive'][k] for k in ('bytes','sha256')}
    assert set(proof['sources']) == set(FLAGS) and proof['cases'] == 1 and proof['unit'] == 53
    for kind, ref in proof['sources'].items():
        result = receipt(ref)
        assert all(result.get('result',result)[flag] is True for flag in FLAGS[kind])
    receipt(row['archive_readback'])
    data = encoded(dict(historical=row, reports=proof['sources'], roundoff_sha256=sha, reference_sha256=revision))
    path = ROOT/'revised-receipt-readbacks'/('unit53-roundoff-join-'+digest(data)+'.json')
    save_once(path,data)
    return dict(unit=53, events=proof['events'], factor_rows=proof['rows'], database_sha256=r['database_sha256'],
                mode='historical_six_checks_and_reviewed_roundoff', proof=str(path.relative_to(ROOT)),sha256=digest(data))
