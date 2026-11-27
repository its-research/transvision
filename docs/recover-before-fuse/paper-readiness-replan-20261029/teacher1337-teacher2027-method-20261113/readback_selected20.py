"""Independent complete-byte readback of the new teacher2027-method production.

Run only as a separate ClearML task after the producer reaches completed.
This establishes byte integrity and coverage. Numerical acceptance remains
a separate requirement.
"""
from collections import Counter
import gzip
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
import tarfile

import requests
from clearml import Task
from clearml.backend_api.session import Session

PRODUCER = '254bf38b60e541e49dc048651a00feca'
SELECTED = ['0000','0002','0004','0005','0008','0018','0022','0023','0034','0036',
            '0041','0049','0054','0062','0066','0068','0070','0081','0082','0093']
MEMBERS = {'audit.jsonl','plan.json','predictions.jsonl','receipt.json',
           'resources.json','sequence-0.sqlite','timings.json'}

def metadata(artifact):
    return dict(bytes=artifact.size,sha256=artifact.hash,url=artifact.url)

class DigestReader:
    def __init__(self, raw, expected):
        self.raw=raw
        self.expected=expected
        self.count=0
        self.digest=hashlib.sha256()
        self.last_report=0

    def read(self, size):
        block=self.raw.read(size)
        self.count+=len(block)
        assert self.count<=self.expected
        self.digest.update(block)
        if self.count-self.last_report>=1024**3:
            print(json.dumps(dict(readback_bytes=self.count,total_bytes=self.expected)),flush=True)
            self.last_report=self.count
        return block

def response(artifact):
    result=requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                        stream=True,allow_redirects=False,timeout=(20,180))
    assert result.status_code==200
    assert result.headers.get('Content-Encoding','identity')=='identity'
    result.raw.decode_content=False
    return result

def read_small_artifact(artifact):
    assert 0 < artifact.size < 16 * 1024**2
    with response(artifact) as stream:
        raw = stream.raw.read(artifact.size + 1)
        assert len(raw) == artifact.size and stream.raw.read(1) == b''
    assert hashlib.sha256(raw).hexdigest() == artifact.hash
    return json.loads(raw)

def upload_report(task, key, path):
    raw = path.read_bytes()
    expected = (len(raw), hashlib.sha256(raw).hexdigest())
    if not task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True):
        raise RuntimeError(f'ClearML did not upload {key}')
    saved = Task.get_task(task_id=task.id).artifacts[key]
    if (saved.size, saved.hash) != expected:
        raise RuntimeError(f'ClearML registered different bytes for {key}')
    return {'bytes': expected[0], 'sha256': expected[1]}

def read_member(archive, member, destination=None):
    """Hash an entire member, optionally staging its bytes for the numerical verifier."""
    digest = hashlib.sha256()
    count = 0
    writer = destination.open('xb') if destination is not None else nullcontext()
    with writer as target, archive.extractfile(member) as source:
        for block in iter(lambda: source.read(4 * 1024**2), b''):
            digest.update(block)
            count += len(block)
            if target is not None:
                target.write(block)
    assert count == member.size
    return {'bytes': count, 'sha256': digest.hexdigest()}

def verify_receipt_coverage(receipt, expected_events):
    reports = receipt['ranks']
    assert sorted(report['rank'] for report in reports) == list(range(4))
    for report in reports:
        rank = report['rank']
        sequences = report['sequences']
        assert report['seed'] == 1337 and report['world_size'] == 4
        assert report['all_sequences_completed'] is True
        assert [item['sequence_id'] for item in sequences] == SELECTED[rank::4]
        for item in sequences:
            count = expected_events[item['sequence_id']]
            assert count > 0
            assert item['expected_events'] == item['committed_events'] == count
            assert item['completed'] is True and item['failure'] is None
        assert report['events_committed'] == sum(item['committed_events'] for item in sequences)

def read_rank(artifact, rank, staging_root=None):
    """Verify a registered rank archive and optionally stage checked regular members."""
    expected = set(SELECTED[rank::4])
    files = {sequence: {} for sequence in expected}
    rank_directory = f'rank-{rank}'
    if staging_root is not None:
        (staging_root / rank_directory).mkdir(exist_ok=False)
    with response(artifact) as stream:
        reader = DigestReader(stream.raw, artifact.size)
        seen = set()
        with gzip.GzipFile(fileobj=reader, mode='rb') as decoded, tarfile.open(fileobj=decoded, mode='r|') as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                assert not path.is_absolute() and '..' not in path.parts
                assert path.parts and path.parts[0] == rank_directory
                assert path not in seen
                seen.add(path)
                if member.isdir():
                    assert len(path.parts) == 1 or (len(path.parts) == 2 and path.parts[1] in expected)
                    continue
                assert member.isfile() and len(path.parts) == 3
                _, sequence, name = path.parts
                assert sequence in expected and name in MEMBERS and name not in files[sequence]
                destination = None
                if staging_root is not None:
                    destination = staging_root / rank_directory / sequence / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                pin = read_member(archive, member, destination)
                files[sequence][name] = pin
                print(json.dumps(dict(rank=rank, sequence=sequence, member=name, bytes=pin['bytes'])), flush=True)
            while decoded.read(4 * 1024**2):
                pass
        assert reader.read(1) == b''
        assert reader.count == artifact.size and reader.digest.hexdigest() == artifact.hash
    assert all(set(items) == MEMBERS for items in files.values())
    return files

def verify_producer(producer):
    assert str(producer.status)=='completed'
    params=producer.get_parameters()
    plan=json.loads(params['General/plan'])
    assert plan['seed']==1337 and plan['selected_sequences']==SELECTED and plan['world_size']==4
    encoded=json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    assert hashlib.sha256(encoded).hexdigest()==params['General/recipe_sha256']
    assert hashlib.sha256(producer.data.script.diff.encode()).hexdigest()==plan['bootstrap_sha256']
    artifact_keys = {'receipt', 'exclusive-source-manifest', *(f'replay-rank{rank}' for rank in range(4))}
    before_all = {key: metadata(producer.artifacts[key]) for key in artifact_keys}
    receipt = read_small_artifact(producer.artifacts['receipt'])
    assert receipt['failure'] is None and receipt['all_selected20_sequences_completed'] is True
    assert receipt['task_id'] == PRODUCER and receipt['selected_sequences'] == SELECTED
    # Production adds the cache directory after locating its pinned manifest.
    assert receipt['plan'] == dict(plan, cache_relative_root='cache/cache-v2')
    schedule = plan['events']
    event_artifact = Task.get_task(task_id=schedule['task']).artifacts[schedule['key']]
    assert (event_artifact.size, event_artifact.hash) == (schedule['bytes'], schedule['sha256'])
    events = read_small_artifact(event_artifact)['events']
    assert len(events) == 7445
    expected_events = Counter(event['sequence_id'] for event in events)
    assert len(expected_events) == 46
    verify_receipt_coverage(receipt, expected_events)
    manifest = read_small_artifact(producer.artifacts['exclusive-source-manifest'])
    assert manifest['bootstrap_sha256'] == plan['bootstrap_sha256']
    assert manifest['patches'] == plan['exclusive_patches']
    assert manifest['configuration'] == plan['configuration']
    assert manifest['original_source'] == plan['source']
    assert manifest['source_replacements'] == plan['source_replacements']
    assert manifest['CPU_capacity_candidate_admission'] == plan['CPU_capacity_candidate_admission']
    return params['General/recipe_sha256'], expected_events, before_all

def main():
    if not __debug__:
        raise RuntimeError('Independent readback requires enabled assertions')
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                   task_name='teacher1337 selected20 independent full archive readback',
                   auto_connect_frameworks=False,auto_connect_arg_parser=False)
    producer=Task.get_task(task_id=PRODUCER)
    recipe_sha256, expected_events, before_all = verify_producer(producer)
    root=Path('/clearml_agent_cache')/('rbf1337-independent-readback-'+task.id)
    root.mkdir(exist_ok=False)
    summaries={}
    reports={}
    for rank in range(4):
        key='replay-rank'+str(rank)
        artifact=producer.artifacts[key]
        before=metadata(artifact)
        files = read_rank(artifact, rank)
        producer.reload()
        assert str(producer.status)=='completed' and metadata(producer.artifacts[key])==before
        result=dict(rank=rank,artifact=before,files=files,complete_archive_SHA_and_EOF=True,
                    all_members_read_in_full=True,numerical_acceptance=False)
        path=root/(key+'.json')
        path.write_text(json.dumps(result,indent=2))
        reports[key+'-readback'] = upload_report(task, key+'-readback', path)
        summaries[key]=result
    producer.reload()
    assert str(producer.status) == 'completed'
    assert {key: metadata(producer.artifacts[key]) for key in before_all} == before_all
    assert len({sid for value in summaries.values() for sid in value['files']})==20
    summary=dict(producer=PRODUCER,readback_task=task.id,selected_sequences=SELECTED,archive_count=4,member_count=140,
                 complete_byte_readback=True,independent_numeric_accepted=False,
                 producer_artifacts=before_all, ranked_readback_reports=reports,
                 expected_events_by_sequence={sequence: expected_events[sequence] for sequence in SELECTED},
                 production_recipe_SHA256=recipe_sha256)
    path=root/'summary.json';path.write_text(json.dumps(summary,indent=2))
    upload_report(task, 'readback-summary', path)
    task.close()

if __name__=='__main__':
    main()
