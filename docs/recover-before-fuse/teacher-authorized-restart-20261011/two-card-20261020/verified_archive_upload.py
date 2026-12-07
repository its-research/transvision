"""Release only a newly generated archive after full remote byte verification.

Raw rank directories, prior results, and failed transfers remain untouched.
Injected into the standalone producer; uses its existing authenticated routing.
"""
def upload_verified_archive(task, key, archive):
    assert archive.is_file() and not archive.is_symlink()
    assert archive.name == key + '.tar.gz' and key.startswith('replay-rank')
    expected_size = archive.stat().st_size
    expected_sha = sha(archive)
    task.upload_artifact(key, artifact_object=archive, wait_on_upload=True)
    task.reload()
    artifact = task.artifacts[key]
    assert artifact.size == expected_size and artifact.hash == expected_sha
    total = 0
    digest = hashlib.sha256()
    with requests.get(routed_url(artifact.url),
                      headers={'Authorization': 'Bearer ' + Session().token},
                      timeout=(10,120), stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        assert response.status_code == 200
        for block in response.iter_content(1024**2):
            total += len(block)
            assert total <= expected_size, 'remote archive longer than registered input'
            digest.update(block)
    assert total == expected_size and digest.hexdigest() == expected_sha, 'remote archive byte mismatch'
    assert archive.stat().st_size == expected_size and sha(archive) == expected_sha
    receipt = archive.with_name(key + '-byte-readback.json')
    write(receipt, {'task_id':task.id,'artifact':key,'bytes':total,'sha256':expected_sha,
                    'full_remote_byte_readback':True,'raw_rank_directory_preserved':True,
                    'scientific_acceptance':False})
    task.upload_artifact(key + '-byte-readback', artifact_object=receipt, wait_on_upload=True)
    archive.unlink()
