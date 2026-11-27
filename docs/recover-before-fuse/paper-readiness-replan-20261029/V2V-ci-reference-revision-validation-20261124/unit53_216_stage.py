"""Stage the source-bound ClearML unit 53 review as a separate SSH attempt."""
import json
import subprocess

from collect_revised_coverage import CoverageReader, ROOT
from join_216_stage import SSH, put, stream_archive
from prepare_control_census import digest, metadata_for
from prepare_resumed_ci_reviews import FIRST, assignments, build, collect

REMOTE = '/run/media/lbin/data/recover-before-fuse/V2V-unit53-ci-216-20261126'
TASK = 'b72347778d644d59bae9a95419e8f522'
SAMPLE_KEY = 'ci-reference-revision-samples'


def stage():
    client = CoverageReader()
    job = client.get_task(TASK)
    reg, = [r for p in ROOT.glob('resumed-ci-successor-*.json')
            for r in [json.loads(p.read_bytes())] if r['task'] == TASK]
    assert reg['units'] == [53] and job['parent'] == FIRST
    src = job['script']['diff']
    values = assignments(src, {'SAMPLE_TASK', 'REVIEWS'})
    assert digest(src.encode()) == reg['source_sha256']
    assert build(client.get_task(FIRST)['script']['diff'], values['REVIEWS']) == src
    assert set(values['REVIEWS']) == {'53'}
    spec = values['REVIEWS']['53']
    charge_task = client.get_task(reg['charge_task'])
    assert 53 in collect(client, charge_task, [53, 77])
    sample = client.get_task(values['SAMPLE_TASK'])
    assert sample['status'] == 'completed'
    a = metadata_for(sample, SAMPLE_KEY)
    sample_pin = dict(task=sample['id'], key=SAMPLE_KEY, bytes=a['content_size'], sha256=a['hash'])
    archive_pin = json.loads(spec['manifest'])['archive']
    refs = {'sample.json': sample_pin, 'charges.json': spec['charge'], 'archive.tar.gz': archive_pin}
    subprocess.run([*SSH, f'mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p {REMOTE}/inputs'], check=True)
    put('registered-source.py', src.encode(), remote_root=REMOTE)
    for name, pin in refs.items():
        task = client.get_task(pin['task'])
        art = metadata_for(task, pin['key'])
        assert (art['content_size'], art['hash']) == (pin['bytes'], pin['sha256'])
        if name == 'archive.tar.gz':
            stream_archive(client, art, name, pin, remote_root=REMOTE)
        else:
            body = client.read_artifact(art)
            assert (len(body), digest(body)) == (pin['bytes'], pin['sha256'])
            put(name, body, remote_root=REMOTE)
        print(name, pin['bytes'], 'verified', flush=True)
    route = dict(registration=reg, refs=refs, archive_worker=job.get('last_worker'))
    put('stage.json', json.dumps(route, sort_keys=True).encode(), remote_root=REMOTE)


if __name__ == '__main__':
    stage()
