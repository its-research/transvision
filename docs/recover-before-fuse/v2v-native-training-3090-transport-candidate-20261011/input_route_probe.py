"""Local candidate for a bounded ClearML input-route probe; not deployed.

No training, package transport, metadata edits, or task retry. Reads 4096 bytes
per already-qualified input from its explicitly bound candidate route.
"""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit


def probe(spec, transport, expected_prefix_sha, session, get):
    from clearml import Task
    owner = Task.get_task(task_id=spec['task'])
    if str(owner.status) != 'completed':
        raise ValueError('input owner is not completed')
    asset = owner.artifacts[spec['key']]
    if asset.hash != spec['sha256'] or asset.size != spec['bytes']:
        raise ValueError('input registration changed')
    if (transport['input_owner'] != spec['task'] or transport['input_key'] != spec['key']
            or transport['registered_url'] != asset.url or transport['sha256'] != asset.hash
            or transport['full_byte_readback_sha256'] != asset.hash
            or transport['bytes'] != asset.size):
        raise ValueError('explicit transport evidence differs')
    old, new = urlsplit(asset.url), urlsplit(transport['candidate_url'])
    if (old.scheme != 'http' or old.netloc != '10.100.35.118:8081'
            or new.scheme != 'http' or new.netloc != '10.100.34.118:8081'
            or old.path != new.path or old.query != new.query or old.fragment or new.fragment):
        raise ValueError('unexpected input route')
    with get(transport['candidate_url'],
             headers={'Authorization': 'Bearer ' + session.token, 'Range': 'bytes=0-4095'},
             stream=True, timeout=(10, 20), allow_redirects=False) as response:
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes 0-4095/{asset.size}':
            raise ValueError('exact bounded range response required')
        payload = bytearray()
        for block in response.iter_content(4096):
            payload.extend(block)
            if len(payload) > 4096:
                raise ValueError('range response exceeded probe budget')
        if len(payload) != 4096 or hashlib.sha256(payload).hexdigest() != expected_prefix_sha:
            raise ValueError('input prefix differs from independently verified full file')
    return dict(input_owner=spec['task'], input_key=spec['key'], bytes_read=4096,
                prefix_sha256=expected_prefix_sha, registered_sha256=asset.hash,
                full_remote_input_readback=False, prefix_reachable_and_verified=True)


def main():
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='V2V 3090 explicitly bound input route probe',
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False)
    result = dict(task_id=task.id, scientific_acceptance=False, training_executed=False,
                  gpu_runtime_qualification=False, inputs=[])
    try:
        params = task.get_parameters()
        payload = params['General/transport_probe_manifest']
        if hashlib.sha256(payload.encode()).hexdigest() != params['General/transport_probe_manifest_sha256']:
            raise ValueError('probe manifest changed')
        manifest = json.loads(payload)
        task.reload()
        result['actual_worker'] = task.data.last_worker
        if task.data.last_worker != '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7':
            raise ValueError('probe is not on the required 3090 worker')
        if sorted(j['seed'] for j in manifest['jobs']) != [1337, 2027, 3407]:
            raise ValueError('exactly three original seeds required')
        for job in manifest['jobs']:
            result['inputs'].append(probe(job['input_bundle'], job['input_transport'],
                                          job['prefix_sha256'], Session(), requests.get))
        result['all_three_input_prefixes_verified'] = True
    except BaseException as error:
        result.update(all_three_input_prefixes_verified=False,
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        path = Path('input-route-probe-receipt.json')
        path.write_text(json.dumps(result, indent=2) + '\n')
        if not task.upload_artifact('input-route-probe', artifact_object=path, wait_on_upload=True):
            raise RuntimeError('probe receipt upload failed')
    task.close()


if __name__ == '__main__':
    main()
