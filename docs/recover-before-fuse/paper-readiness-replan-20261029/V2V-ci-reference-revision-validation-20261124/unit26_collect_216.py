"""Publish unit 26 only after reading its strict join, CI review and six reports."""
import gzip,json,subprocess
from join_216_collect import RESULTS, publish
from join_216_stage import SSH
from collect_revised_unit_receipts import FLAGS
from prepare_control_census import ROOT, save_once, digest
from prepare_direct_ci_batches import CATALOG,CATALOG_SHA,verify_result

FOLDER=RESULTS/'unit26'
PROOF='unit26-revised-six-check-join.json'
REMOTE='/mnt/data/recover-before-fuse/V2V-unit26-optimized-20261127-r2/acceptance'

def make_entry(folder,revision):
    doc=lambda name:json.loads((folder/name).read_bytes())
    pin=lambda name:digest((folder/name).read_bytes())
    p=doc(PROOF);assert p['unit']==26 and p['reference_sha256']==revision and p['case_acceptance_verified'] is True
    assert digest(CATALOG.read_bytes())==CATALOG_SHA
    src=next(v for v in json.loads(CATALOG.read_bytes())['units'] if v['unit']==26)
    w=json.loads(gzip.decompress((folder/'unit26-direct-ci-review.json.gz').read_bytes()))
    assert doc('unit26-terminal.json')['report_sha256']==p['review_sha256']==pin('unit26-direct-ci-review.json.gz')
    verify_result(src,w['review'])
    assert not any(w['review'][k] for k in ('requires_roundoff_review','requires_recursive_candidate_replay'))
    assert p['archive']==src['archive'] and p['producer']==src['producer'] and p['database_sha256']==src['database']['sha256']
    assert set(p['reports'])==set(FLAGS) and p['strict_loop_sha256']=='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
    assert (p['strict_case_totals']['cases'],p['events'],p['factor_rows'])==(1,src['case']['events'],src['case']['expected_original_factor_rows'])
    for k,flags in FLAGS.items():
        name=f'unit26-independent-{k}.json';report=doc(name)
        assert p['reports'][k]==dict(sha256=pin(name),bytes=(folder/name).stat().st_size)
        assert all(report.get('result',report)[flag] is True for flag in flags)
        assert report.get('binding',report)['database_sha256']==p['database_sha256']
    name='unit26-independent-archive-readback.json';r=doc(name)
    assert p['readback_sha256']==pin(name) and r['prior_ci_review_sha256']==p['review_sha256'] and r['all_event_ids_and_serialized_outputs_verified']
    return dict(unit=26,mode='ssh216_direct_six_checks_and_verified_unchanged_ci',proof=str((folder/PROOF).relative_to(ROOT)),sha256=pin(PROOF),
        database_sha256=p['database_sha256'],events=p['events'],factor_rows=p['factor_rows'])

def main():
    rev=digest((ROOT/'project-acceptance-reference.json').read_bytes())
    for name in [PROOF,'unit26-independent-archive-readback.json',*(f'unit26-independent-{k}.json' for k in FLAGS)]:
        raw=subprocess.check_output([*SSH,'cat '+REMOTE+'/result/'+name]);save_once(FOLDER/name,raw)
    entry=make_entry(FOLDER,rev);publish([entry],rev)
    idx=json.loads((ROOT/'revised-coverage-index.json').read_bytes());assert entry in idx['joined'] and 26 not in idx['pending_ids'];print('pending',idx['pending_ids'])
if __name__=='__main__':main()
