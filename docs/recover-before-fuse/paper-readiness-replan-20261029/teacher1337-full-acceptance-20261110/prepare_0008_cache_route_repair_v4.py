"""Prepare a new network-repair generation; retain the failed Task and every once marker."""
from pathlib import Path
import ast
import base64
import copy
import datetime
import hashlib
import json
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
FAILED_TASK = '5c26a913590b41f88e5088804de59f3e'
OLD_ENTRY = '6da98c6ee900d5a4cd5db874b3bf0eceb675bc2ba936c2cab92a7177b2eaf185'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def write(path, text):
    with path.open('x') as stream:
        stream.write(text)


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    old_attempt_path = ROOT / '0008-four-gpu-attempt-once.json'
    old_attempt = json.loads(old_attempt_path.read_bytes())
    assert old_attempt['task_id'] == FAILED_TASK and old_attempt['entry_SHA256'] == OLD_ENTRY
    failed = ROOT / '0008-clearml-complete-readback-once'
    execution = json.loads((failed / 'execution.json').read_bytes())
    manifest = json.loads((failed / 'complete-output-manifest.json').read_bytes())
    assert sha(failed / 'execution.json') == 'fcad0bfa9b5de0d4dc86742293e39383d7476e53e069c008b8d9a88db79d61df'
    assert execution['task_id'] == FAILED_TASK and execution['numerical_execution_started'] is False
    assert execution['error_type'] == 'ConnectTimeout' and '10.100.35.118' in execution['error']
    assert 'preflight' not in execution and 'numeric' not in execution
    assert set(manifest['members']) == {'dispatch-plan.json', 'source-helper-pins.json',
                                      'source7-current-registered-archive.json', 'execution.json'}
    external_path = ROOT / '0008-failed-cache-route-external-full-readback.json'
    external = json.loads(external_path.read_bytes())
    assert external['all_original_small_files_SHA_and_exact_EOF_passed'] is True
    route_path = ROOT / 'cache-v2-explicit-route-full-readback-once/complete.json'
    route = json.loads(route_path.read_bytes())
    assert route['archive_bytes'] == 3175128610
    assert route['archive_SHA256'] == '43dc864cad46f4b85679ba9cb99e3da77321efeafe5bbbae17c2bd3d255f8a81'
    assert route['full_SHA_and_exact_EOF_passed'] and route['original_Task_metadata_unchanged']
    old = (ROOT / 'sequence0008_four_gpu_entry_v3.py').read_text()
    assert sha(ROOT / 'sequence0008_four_gpu_entry_v3.py') == OLD_ENTRY
    node = next(n for n in ast.parse(old).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'SOURCES' for t in n.targets))
    sources = ast.literal_eval(node.value)
    old_line = old.splitlines()[node.lineno - 1]
    assert old_line == 'SOURCES = ' + repr(sources)
    helper = ROOT / 'explicit_cache_v2_transport.py'
    raw = helper.read_bytes()
    compile(raw, str(helper), 'exec')
    sources[helper.name] = dict(bytes=len(raw), sha256=sha(helper), base64=base64.b64encode(raw).decode())
    new_line = 'SOURCES = ' + repr(sources)
    new = old.replace(old_line, new_line, 1)
    needle = "        source_reader = module('frozen_registered_original7_reader',controls/'verify_registered_source_seven.py',SOURCES['verify_registered_source_seven.py']['sha256'])"
    addition = "        cache_transport = module('explicit_original_cache_route',controls/'explicit_cache_v2_transport.py',SOURCES['explicit_cache_v2_transport.py']['sha256'])\n"
    assert new.count(needle) == 1
    new = new.replace(needle, addition + needle)
    download_old = '            shared.download(asset,path)'
    download_new = "            report.setdefault('asset_downloads', []).append(cache_transport.download(shared,asset,path))"
    assert new.count(download_old) == 1
    new = new.replace(download_old, download_new)
    restored = new.replace(new_line, old_line, 1).replace(addition, '', 1).replace(download_new, download_old, 1)
    assert restored == old
    compile(new, 'sequence0008_four_gpu_entry_v4.py', 'exec')
    entry = ROOT / 'sequence0008_four_gpu_entry_v4.py'
    write(entry, new)
    preparation = json.loads((ROOT / '0008-four-gpu-preparation-v3.json').read_bytes())
    preparation.update(at=datetime.datetime.now().astimezone().isoformat(), entry=str(entry),
        entry_bytes=entry.stat().st_size, entry_SHA256=sha(entry),
        transport_repair_of_Task=FAILED_TASK, failed_Task_numerical_execution_started=False,
        failed_Task_execution_SHA256=sha(failed / 'execution.json'),
        failed_Task_external_readback_SHA256=sha(external_path),
        cache_route_full_readback_SHA256=sha(route_path),
        all_existing_entry_functions_except_explicit_download_dispatch_unchanged=True,
        full_reverse_entry_bytes_equal=True, original_failed_attempt_marker_SHA256=sha(old_attempt_path))
    preparation['helper_SHA256'][helper.name] = sha(helper)
    save(ROOT / '0008-four-gpu-preparation-v4.json', preparation)
    check = (ROOT / 'check_0008_four_gpu_lifecycle_v3.py').read_text().replace('entry_v3.py', 'entry_v4.py')
    write(ROOT / 'check_0008_four_gpu_lifecycle_v4.py', check)
    folder = ROOT / '0008-four-gpu-lifecycle-v4-once'
    folder.mkdir()
    for name in ['test', 'output']:
        (folder / name).mkdir()
    container = 'rbf0008-cache-route-v4-controls-20261110'
    control = "import subprocess,sys; subprocess.run([sys.executable,'-B','/controls/check_explicit_cache_v2_transport.py'],check=True); subprocess.run([sys.executable,'-B','/controls/check_0008_four_gpu_lifecycle_v4.py'],check=True)"
    command = ['docker', 'run', '--name', container, '--restart=no', '--pull=never', '--read-only', '--network=none',
        '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'TMPDIR=/test',
        '--mount', 'type=bind,source=' + str(ROOT) + ',target=/controls,readonly',
        '--mount', 'type=bind,source=' + str(folder/'test') + ',target=/test',
        '--mount', 'type=bind,source=' + str(folder/'output') + ',target=/output',
        '--entrypoint', 'python3', IMAGE, '-B', '-c', control]
    actual = subprocess.run(command, capture_output=True, text=True)
    inspect = json.loads(subprocess.check_output(['docker', 'inspect', container]))[0]
    write(folder / 'stdout.log', actual.stdout)
    write(folder / 'stderr.log', actual.stderr)
    save(folder / 'terminal.json', dict(container_id=inspect['Id'], state=inspect['State'],
        actual_client_exit_code=actual.returncode, command=command))
    assert actual.returncode == 0 and inspect['State']['ExitCode'] == 0 and not inspect['State']['OOMKilled'], actual.stderr
    lines = [json.loads(line) for line in actual.stdout.splitlines() if line.startswith('{')]
    assert lines[0]['positive_controls'] == 2 and lines[0]['negative_controls'] == 20
    save(ROOT / '0008-four-gpu-synthetic-controls-v4.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
        entry_SHA256=sha(entry), actual_container_exit_code=0, container_id=inspect['Id'],
        real_teacher_payload_opened=False, passed=True, transport_controls=lines[0],
        lifecycle_report=lines[-1], terminal_SHA256=sha(folder/'terminal.json')))
    controller = (ROOT / 'run_0008_four_gpu_v3.py').read_text().replace('v3', 'v4')
    controller = controller.replace("attempt = ROOT/'0008-four-gpu-attempt-once.json'",
        "attempt = ROOT/'0008-cache-route-repair-attempt-once.json'")
    marker = '    predecessor = receiver.prior24()\n'
    guard = '''    previous = json.loads((ROOT/'0008-four-gpu-attempt-once.json').read_bytes())
    assert previous['task_id'] == prepared['transport_repair_of_Task']
    assert sha(ROOT/'0008-four-gpu-attempt-once.json') == prepared['original_failed_attempt_marker_SHA256']
    previous_task = Task.get_task(task_id=previous['task_id'])
    previous_task.reload()
    assert str(previous_task.status) == 'failed'
    assert hashlib.sha256(previous_task.data.script.diff.encode()).hexdigest() == previous['entry_SHA256']
    assert previous_task.artifacts['execution'].hash == prepared['failed_Task_execution_SHA256']
    assert sha(ROOT/'0008-failed-cache-route-external-full-readback.json') == prepared['failed_Task_external_readback_SHA256']
    assert sha(ROOT/'cache-v2-explicit-route-full-readback-once/complete.json') == prepared['cache_route_full_readback_SHA256']
'''
    assert controller.count(marker) == 1
    controller = controller.replace(marker, marker + guard)
    marker = "                automatic_retry=False,original_six_and_factor_assertions_unchanged=True,"
    controller = controller.replace(marker,
        "                transport_repair_of_Task=prepared['transport_repair_of_Task'],\n"
        "                failed_Task_external_readback_SHA256=prepared['failed_Task_external_readback_SHA256'],\n"
        "                cache_route_full_readback_SHA256=prepared['cache_route_full_readback_SHA256'],\n" + marker)
    controller = controller.replace('teacher1337 original0008 four-card isolated full verification once 20261110',
        'teacher1337 original0008 explicit cache route repair v4 once 20261110')
    compile(controller, 'run_0008_four_gpu_v4.py', 'exec')
    write(ROOT / 'run_0008_four_gpu_v4.py', controller)
    print(json.dumps({'entry_SHA256': sha(entry), 'controller_SHA256': sha(ROOT/'run_0008_four_gpu_v4.py'),
        'original_failed_Task_preserved': FAILED_TASK, 'original_numeric_not_started': True,
        'full_reverse_entry_bytes_equal': True, 'transport_and_lifecycle_controls_passed': True,
        'new_Task_created': False}))


if __name__ == '__main__':
    main()
