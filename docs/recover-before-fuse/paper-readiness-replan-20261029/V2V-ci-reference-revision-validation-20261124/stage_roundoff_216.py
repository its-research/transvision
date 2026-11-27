"""Stage three immutable archives and their previous CI receipts for sequential review."""
import base64
import gzip
import json
import subprocess

from collect_revised_coverage import CoverageReader, ROOT
from direct_ci_case import PREFILTER, verify_result
from join_216_stage import SSH, put, stream_archive
from prepare_control_census import digest, metadata_for
from prepare_direct_ci_batches import CATALOG,CATALOG_SHA
from prepare_historical_ci_followup import json_receipt
from prepare_same_sequence_ci_controls import assignments

REMOTE='/run/media/lbin/data/recover-before-fuse/V2V-roundoff-53-75-78-216'
PRIOR53='/run/media/lbin/data/recover-before-fuse/V2V-unit53-ci-216-20261126-steps8/result'
ARCH53='/run/media/lbin/data/recover-before-fuse/V2V-unit53-ci-216-20261126/inputs/archive.tar.gz'
GROUP='4f736aa0098b4b70b531c718bbd53628'


def stage(metadata_only=False):
    c=CoverageReader()
    subprocess.run([*SSH,f'mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p {REMOTE}/inputs'],check=True)
    def save(name,data):
        put(name,data,remote_root=REMOTE)
    source=c.get_task('b72347778d644d59bae9a95419e8f522')['script']['diff']
    refs=assignments(source,{'PACKAGE','PACKAGE_SHA','FILES'})
    packed=base64.b64decode(refs['PACKAGE'],validate=True)
    assert digest(packed)==refs['PACKAGE_SHA']=='8abf20e0d3d7e0edd48b76c6a71036cd25b3fc3230fce617f10a905449e1a1c9'
    save('runtime.zip',packed)
    spec=json.loads((ROOT/'resumed-activation-inputs/unit53.json').read_bytes())
    prior=subprocess.check_output([*SSH,f'cat {PRIOR53}/unit53-resumed-ci-review.json'])
    terminal=subprocess.check_output([*SSH,f'cat {PRIOR53}/terminal.json'])
    t=json.loads(terminal); doc=json.loads(prior)
    assert t['numerical_review_complete'] and digest(prior)==t['files']['unit53-resumed-ci-review.json']
    assert doc['unit']==53 and doc['archive']==spec['archive'] and doc['database_sha256']==spec['database_sha256']
    assert doc['manifest_sha256']==digest((ROOT/'resumed-activation-inputs/unit53.json').read_bytes())
    save('unit53-prior.json',prior);save('unit53-terminal.json',terminal)
    target=f'{REMOTE}/inputs/unit53.tar.gz'
    subprocess.run([*SSH,f'test -e {target} || ln {ARCH53} {target}'],check=True)
    rows=[dict(unit=53,archive=spec['archive'],database=spec['database'],manifest=PREFILTER,
        prior_sha=digest(prior),prior_task=doc['task'],prior_terminal_sha=digest(terminal),
        histories=doc['late_histories'],steps=doc['logical_late_ci_steps'],prior_differing=doc['non_bitwise_final_states'])]
    assert doc['requires_roundoff_review'] and not doc['requires_recursive_replay']
    raw=CATALOG.read_bytes();assert digest(raw)==CATALOG_SHA
    catalog={d['unit']:d for d in json.loads(raw)['units']}
    group=c.get_task(GROUP)
    for n in (75,78):
        key=f'unit{n}-direct-ci-review'
        blob,ref=json_receipt(c,group,key)
        wrapper=json.loads(gzip.decompress(blob));r=wrapper['review'];row=catalog[n]
        verify_result(row,r)
        assert wrapper['task']==GROUP and wrapper['worker']==group['last_worker'] and r['requires_roundoff_review'] and not r['requires_recursive_candidate_replay']
        save(f'unit{n}-prior.json.gz',blob)
        pin=dict(task=row['producer'],**row['archive'])
        art=metadata_for(c.get_task(pin['task']),pin['key'])
        assert (art['content_size'],art['hash'])==(pin['bytes'],pin['sha256'])
        if not metadata_only:
            stream_archive(c,art,f'unit{n}.tar.gz',pin,remote_root=REMOTE)
        h=r['late_replay']
        rows.append(dict(unit=n,archive=pin,database=dict(member=wrapper['member'],**row['database']),
                    manifest=row['production_manifest_sha256'],prior_sha=digest(blob),prior_task=GROUP,
                    histories=h['late_histories'],steps=h['intermediate_CI_calls'],prior_differing=h['final_states_differing_at_bit_level']))
    decision=(ROOT/'project-acceptance-reference.json').read_bytes()
    save('decision.json',decision)
    manifest=dict(units=rows,package_sha=refs['PACKAGE_SHA'],files=refs['FILES'],decision_sha=digest(decision))
    save('stage.json',json.dumps(manifest,sort_keys=True).encode())
    print([(r['unit'],r['histories'],r['steps']) for r in rows],flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--metadata-only',action='store_true')
    stage(ap.parse_args().metadata_only)
