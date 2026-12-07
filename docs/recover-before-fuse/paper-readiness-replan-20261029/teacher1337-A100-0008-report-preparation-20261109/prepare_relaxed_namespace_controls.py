"""Linux-only preparation, exact replacements and synthetic controls; never submit."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OPTIONS = ['seccomp=unconfined', 'apparmor=unconfined']


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    out = ROOT / 'relaxed-preparation-once'
    out.mkdir(exist_ok=False)
    result = dict(Task_created=False, actual_probe_run=False)
    try:
        raw = (ROOT / 'probe_namespace_relaxed_once.py').read_bytes()
        ast.parse(raw)
        sha = hashlib.sha256(raw).hexdigest()
        source = (ROOT / 'dispatch_namespace_once.py').read_text()
        source = source.replace('bc8cdd92950b697cb619c39f9371436e18ed9af8938ab0d11fbe0a28246d3f2c', sha)
        source = source.replace('6220', str(len(raw)))
        source = source.replace('0008-A100-isolation-probe-once', '0008-A100-single-container-policy-relaxation-once')
        source = source.replace('probe_0008_execution_namespace.py', 'probe_namespace_relaxed_once.py')
        source = source.replace('namespace-attempt.json', 'relaxed-namespace-attempt.json')
        source = replace_once(source, "'numerical_execution', 'extra_privileges', 'modify_existing_tasks'", "'numerical_execution', 'modify_existing_tasks'")
        source = replace_once(source, "        assert g[k] is False\n", "        assert g[k] is False\n    assert g['extra_privileges'] is True\n    assert g['security_options'] == ['seccomp=unconfined', 'apparmor=unconfined']\n    assert g['privileged_container'] is False and g['additional_capabilities'] is False\n")
        source = replace_once(source, '-e NVIDIA_DRIVER_CAPABILITIES=compute,utility', '-e NVIDIA_DRIVER_CAPABILITIES=compute,utility --security-opt seccomp=unconfined --security-opt apparmor=unconfined')
        source = source.replace('teacher1337 0008 isolation probe once', 'teacher1337 0008 single container relaxed isolation once')
        ast.parse(source)
        with (ROOT / 'dispatch_relaxed_namespace_once.py').open('x') as f:
            f.write(source)
        collector = (ROOT / 'collect_namespace_once.py').read_text()
        collector = collector.replace('from dispatch_namespace_once import', 'from dispatch_relaxed_namespace_once import')
        collector = collector.replace('from probe_0008_execution_namespace import', 'from probe_namespace_relaxed_once import')
        collector = collector.replace('namespace-attempt.json', 'relaxed-namespace-attempt.json')
        collector = collector.replace('namespace-terminal-readback-once', 'relaxed-namespace-terminal-readback-once')
        collector = replace_once(collector, "'model_or_database_read', 'extra_privileges_requested', 'automatic_retry'", "'model_or_database_read', 'automatic_retry'")
        collector = replace_once(collector, "        assert report[key] is False\n", "        assert report[key] is False\n    assert report['extra_privileges_requested'] is True\n    assert report['requested_security_options'] == ['seccomp=unconfined', 'apparmor=unconfined']\n    assert report['privileged_container_requested'] is False\n    assert report['additional_capabilities_requested'] is False\n    assert report['observed_policy'] == dict(seccomp='0', capabilities='00000000a80425fb', apparmor='unconfined')\n")
        ast.parse(collector)
        with (ROOT / 'collect_relaxed_namespace_once.py').open('x') as f:
            f.write(collector)
        d = load('dispatch_relaxed_namespace_once')
        c = load('collect_relaxed_namespace_once')
        grant = dict(approved=True, actual_human_reply='SYNTHETIC ONLY',
            scope='0008-A100-single-container-policy-relaxation-once', entry_sha256=sha,
            entry_bytes=len(raw), API=d.API, destination=d.DEST, attempts=1,
            automatic_retry=False, numerical_execution=False, extra_privileges=True,
            modify_existing_tasks=False, security_options=OPTIONS, privileged_container=False,
            additional_capabilities=False)
        d.authority(grant)
        rejected = 0
        for key, value in grant.items():
            altered = copy.deepcopy(grant)
            altered[key] = not value if type(value) is bool else 2 if type(value) is int else [] if type(value) is list else ''
            try:
                d.authority(altered)
            except (AssertionError, KeyError):
                rejected += 1
            else:
                raise AssertionError('accepted altered grant: ' + key)
        worker = '10.100.34.18-A100:gpu4,5,6,7'
        report = dict(task_id='synthetic', worker=worker, entry_sha256=sha, numeric_executed=False,
            model_or_database_read=False, automatic_retry=False, extra_privileges_requested=True,
            requested_security_options=OPTIONS, privileged_container_requested=False,
            additional_capabilities_requested=False, observed_policy=dict(seccomp='0', capabilities='00000000a80425fb', apparmor='unconfined'),
            status='isolation_admission_passed', child_exit_code=0, full_output_capacity_admitted=False,
            actual_original_namespace_not_yet_admitted=True,
            gpus=[dict(uuid=str(i), minor=i, name='A100') for i in range(4, 8)],
            child=dict(read_only_write_errno=30, exact_original_control_bytes=True,
                network_namespace_differs=True, mount_namespace_differs=True,
                network_interfaces=['lo'], numeric_executed=False, resource_limits_added=False))
        c.validate(report, 'synthetic', worker)
        bad = dict(extra_privileges_requested=False, requested_security_options=[],
            privileged_container_requested=True, additional_capabilities_requested=True,
            observed_policy={}, child_exit_code=1, full_output_capacity_admitted=True,
            actual_original_namespace_not_yet_admitted=False, gpus=[], task_id='wrong',
            entry_sha256='wrong', numeric_executed=True, model_or_database_read=True)
        for key, value in bad.items():
            altered = copy.deepcopy(report)
            altered[key] = value
            try:
                c.validate(altered, 'synthetic', worker)
            except (AssertionError, KeyError):
                continue
            raise AssertionError('accepted altered report: ' + key)
        result.update(status='software_controls_passed', grant_rejections=rejected,
            report_rejections=len(bad), entry_bytes=len(raw), entry_sha256=sha,
            actual_human_grant=None, files={})
        for name in ['probe_namespace_relaxed_once.py', 'dispatch_relaxed_namespace_once.py', 'collect_relaxed_namespace_once.py']:
            b = (ROOT / name).read_bytes()
            result['files'][name] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    except BaseException as exc:
        result.update(status='failed_preserve_no_retry', error=repr(exc))
        raise
    finally:
        (out / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
