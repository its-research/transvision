"""Run the portable Linux evaluator's offline self-test on an admitted ClearML worker."""
import argparse
import hashlib
import json

from collect_native_clearml import CoverageReader, metadata_for
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, ROOT, asset
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest

PACKAGE = ROOT / 'native-resource-linux-evaluator-package.json'
UPLOAD = ROOT / 'native-resource-linux-evaluator-upload.json'
ADMISSION = ROOT / 'native-resource-linux-evaluator-admission.json'
REPORT = 'linux-evaluator-runtime-admission'

WORKER = """
import platform

if __name__ == '__main__':
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V offline Linux evaluator runtime self-test',
                     auto_connect_frameworks=False)
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('Linux x86_64 evaluator worker required')
    with TemporaryDirectory(prefix='v2v-offline-evaluator-') as work:
        root = Path(work)
        archive = download(INPUT)
        print('EVALUATOR_RUNTIME_ADMISSION_STEP 1 3 archive_verified', flush=True)
        with tarfile.open(archive) as bundle:
            bundle.extractall(root, filter='data')
        assert sha(root/'python/bin/python3.10') == EXPECTED['executable_sha256']
        output = root/'runtime'
        print('EVALUATOR_RUNTIME_ADMISSION_STEP 2 3 offline_selftest_started', flush=True)
        subprocess.run(['/bin/sh', str(root/'qualify.sh'), str(output)], check=True)
        prepared = json.loads((output/'receipt.json').read_bytes())
        selftest_path = output/'selftest/receipt.json'
        selftest = json.loads(selftest_path.read_bytes())
        assert prepared['python'] == EXPECTED['python']
        assert prepared['lock_sha256'] == EXPECTED['lock_sha256']
        assert prepared['selftest_receipt_sha256'] == sha(selftest_path)
        assert selftest['golden_cases_passed'] and selftest['extended_cases_passed']
        report = root/'v2v-evaluator-admission.json'
        report.write_text(json.dumps(dict(task=task.id, bundle_sha256=INPUT['sha256'],
                          executable_sha256=EXPECTED['executable_sha256'],
                          runtime=prepared, selftest=selftest), indent=2))
        assert task.upload_artifact('linux-evaluator-runtime-admission', report, wait_on_upload=True)
        print('EVALUATOR_RUNTIME_ADMISSION_STEP 3 3 selftest_archived', flush=True)
    task.close()
"""


def worker_program(package, binding):
    head = PREAMBLE.split('CASES =', 1)[0]
    expected = {key: package[key] for key in ('python', 'executable_sha256', 'lock_sha256')}
    program = head + PREAMBLE[PREAMBLE.index('def sha('):] + f'\nINPUT = {binding!r}\nEXPECTED = {expected!r}\n' + WORKER
    compile(program, 'v2v_resource_evaluator_worker.py', 'exec')
    return program


def verified_report(client, task, package):
    meta = metadata_for(task, REPORT)
    raw = client.read_artifact(meta)
    assert len(raw) == meta['content_size']
    assert hashlib.sha256(raw).hexdigest() == meta['hash']
    report = json.loads(raw)
    assert report['task'] == task['id'] and report['bundle_sha256'] == package['archive_sha256']
    assert report['executable_sha256'] == package['executable_sha256']
    runtime, cases = report['runtime'], report['selftest']
    assert runtime['python'] == package['python'] and runtime['lock_sha256'] == package['lock_sha256']
    assert runtime['machine'] in ('x86_64', 'amd64') and runtime['platform'].startswith('Linux')
    assert runtime['reference_original_bytes_checked'] is True
    assert cases['golden_cases_passed'] and cases['extended_cases_passed']
    report.update(worker=task['last_worker'], source_artifact_sha256=meta['hash'])
    return report


def main(enqueue=False):
    package = json.loads(PACKAGE.read_bytes())
    upload = json.loads(UPLOAD.read_bytes())
    assert (upload['archive_sha256'], upload['archive_bytes']) == (package['archive_sha256'], package['archive_bytes'])
    binding = dict(task=upload['task'], key=upload['artifact'], sha256=upload['archive_sha256'], bytes=upload['archive_bytes'])
    program = worker_program(package, binding)
    pin = hashlib.sha256(program.encode()).hexdigest()
    client = CoverageReader()
    task = register_derived_task(client, client.get_task(PARENT), 'V2V Linux evaluator offline self-test ' + pin[:12],
                                 'v2v_resource_evaluator_worker.py', program)
    result = dict(task=task['id'], status=task['status'], script_sha256=pin, package_readback_sha256=digest(PACKAGE))
    if task['status'] == 'completed':
        result['independent_report'] = verified_report(client, task, package)
    elif task['status'] == 'created' and enqueue:
        owner = client.get_task(upload['task'])
        if owner['status'] == 'completed' and asset(owner, upload['artifact']) == binding and (queue := idle_queue(client)):
            client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
            result.update(status=client.get_task(task['id'])['status'], queue=queue['name'])
    pending = ADMISSION.with_suffix('.partial')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(ADMISSION)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enqueue', action='store_true')
    main(parser.parse_args().enqueue)
