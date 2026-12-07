"""Synthetic software controls only; no real HTTP, Task, model or event data."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import types
from unittest.mock import patch

import read_metadata_once as candidate
import verify_registered_attempt_archive as original


def reject(call):
    try:
        call()
    except (AssertionError, ValueError):
        return
    raise AssertionError('negative control accepted')


def main():
    request = dict(authorization=dict(approved=True, scope='teacher2027_metadata_source_readback_once',
                   maximum_attempts=1, automatic_retry=False, source_task=candidate.SOURCE),
                   source_task=candidate.SOURCE, source_status='completed',
                   artifacts={name:dict(bytes=size, sha256=digest, url=candidate.ORIGIN+name)
                              for name,(size,digest) in candidate.SPECS.items()},
                   headers={'Accept-Encoding':'identity'})
    candidate.validate(request)
    changes = [
        lambda p:p['authorization'].update(approved=False),
        lambda p:p['authorization'].update(maximum_attempts=True),
        lambda p:p['authorization'].update(automatic_retry=True),
        lambda p:p.update(source_status='in_progress'),
        lambda p:p.update(source_task='other'),
        lambda p:p['artifacts']['attempt-preservation'].update(bytes=1),
        lambda p:p['artifacts']['attempt-preservation'].update(sha256='0'*64),
        lambda p:p['artifacts']['attempt-preservation'].update(url='http://example.com/source'),
        lambda p:p['headers'].update(Cookie='unrelated'),
        lambda p:p['artifacts'].update(extra={}),
    ]
    for change in changes:
        value=copy.deepcopy(request)
        change(value)
        reject(lambda:candidate.validate(value))
    with patch.object(candidate.platform, 'system', return_value='Darwin'):
        reject(lambda:candidate.main({}))
    require_redirect = candidate.NoRedirect().redirect_request(None,None,302,'',{},candidate.ORIGIN+'redirect')
    assert require_redirect is None
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        archive=root/'synthetic.tar'
        payload=b'{"synthetic":true}\n'
        name='ranks/rank1/verification.json'
        with tarfile.open(archive,'w') as stream:
            member=tarfile.TarInfo(name);member.size=len(payload)
            stream.addfile(member,io.BytesIO(payload))
        digest=hashlib.sha256(archive.read_bytes()).hexdigest()
        index=dict(archive_bytes=archive.stat().st_size,archive_sha256=digest,
                   source_root='/synthetic-owned',all_member_SHA_readback_passed=True,
                   original_directory_retained=True,total_unpacked_file_bytes=len(payload),
                   members=[dict(name=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())])
        with patch.object(original.shutil,'disk_usage',return_value=types.SimpleNamespace(free=10*1024**3)):
            proof=original.verify_archive(archive,index,root/'verified',registered_sha256=digest,
                                          registered_bytes=archive.stat().st_size)
            assert proof['all_member_SHA_independently_readback_passed'] is True
            assert (root/'verified'/name).read_bytes()==payload
            bad=copy.deepcopy(index);bad['members'][0]['sha256']='0'*64
            reject(lambda:original.verify_archive(archive,bad,root/'bad-member',registered_sha256=digest,
                                                 registered_bytes=archive.stat().st_size))
            bad=copy.deepcopy(index);bad['members'][0]['name']='../escape.json'
            reject(lambda:original.verify_archive(archive,bad,root/'bad-path',registered_sha256=digest,
                                                 registered_bytes=archive.stat().st_size))
    print(json.dumps(dict(original_archive_member_verifier_synthetic_passed=True,
                          authority_identity_origin_header_negatives=10,
                          Mac_execution_rejected=True,redirect_refused=True,
                          real_HTTP_or_Task_or_model_or_event_executed=False)))


if __name__=='__main__':
    main()
