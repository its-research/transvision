"""One explicitly approved local fixture conversion plus independent readback."""
from pathlib import Path
import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
import time
import traceback
import fixture_adapter as c
import independent_readback as reader

OUTPUT = c.P / 'once-control-output'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def expected_grant():
    preparation = json.loads((c.P / 'prepared-fixture/preparation.json').read_bytes())
    return {'kind': 'direct_human_v2v_full1993_fixture_control_once_v1', 'approved': True,
            'entry_sha256': c.sha(__file__), 'adapter_sha256': c.sha(c.P / 'fixture_adapter.py'),
            'reader_sha256': c.sha(c.P / 'independent_readback.py'),
            'contract_sha256': c.sha(c.P / 'candidate-contract.json'),
            'preparation_sha256': c.sha(c.P / 'prepared-fixture/preparation.json'),
            'manifest_sha256': preparation['input_manifest']['sha256'],
            'output': str(OUTPUT), 'metric_execution_authorized': False,
            'real_prediction_cohort_admission_granted': False}


def validate_grant(value):
    expected = expected_grant()
    if (value != expected or set(value) != set(expected)
            or any(type(value[k]) is not type(v) for k, v in expected.items())):
        raise ValueError('specific full1993 fixture-control once grant required')
    return expected


def run(grant_path, grant_sha256):
    if c.sha(grant_path) != grant_sha256:
        raise ValueError('human grant SHA differs')
    grant = validate_grant(json.loads(Path(grant_path).read_bytes()))
    if OUTPUT.exists():
        raise ValueError('control attempt already exists; never automatically retry')
    pressure = subprocess.check_output(['/usr/bin/memory_pressure', '-Q'], text=True)
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', pressure)
    if not match or int(match.group(1)) < 15 or shutil.disk_usage(c.P).free < 2 * 1024**3:
        raise ValueError('local memory/disk admission not met; preserve live jobs')
    # This is admission only; no resource count, affinity, or GPU mask is set.
    OUTPUT.mkdir()
    original = c.load_module(c.WRAPPER, '_fixture_control_record_writer')
    original.write_json(OUTPUT / 'human-once-grant.json', grant)
    original.write_json(OUTPUT / 'resource-admission.json',
                        dict(at=now(), memory_pressure=pressure,
                             disk_free_bytes=shutil.disk_usage(c.P).free,
                             new_CPU_RAM_thread_affinity_limits=False, GPU_mask_added=False))
    preparation = json.loads((c.P / 'prepared-fixture/preparation.json').read_bytes())
    manifest = Path(preparation['input_manifest']['path'])
    conversion = OUTPUT / 'conversion'
    delegated = dict(kind='direct_human_v2v_source_matrix_fixture_conversion_once_v1', approved=True,
                     adapter_sha256=grant['adapter_sha256'], contract_sha256=grant['contract_sha256'],
                     manifest_sha256=grant['manifest_sha256'], output=str(conversion),
                     metric_execution_authorized=False, real_prediction_cohort_admission_granted=False)
    delegated_path = OUTPUT / 'adapter-once-grant.json'
    original.write_json(delegated_path, delegated)
    started, wall, cpu = now(), time.monotonic(), time.process_time()
    phase, code = 'source_attested_fixture_conversion', 1
    terminal = {'actual_started': started, 'fixture_control_only': True, 'automatic_retry': False}
    original.write_json(OUTPUT / 'actual-start.json', dict(at=started, phase=phase))
    try:
        c.run_once(grant_path=delegated_path, grant_sha256=c.sha(delegated_path),
                   manifest=manifest, manifest_sha256=grant['manifest_sha256'],
                   source=preparation['source'], output=conversion)
        phase = 'independent_author_geometry_readback'
        result = reader.readback(input_manifest=manifest, input_sha256=grant['manifest_sha256'],
                                 source=preparation['source'], output=conversion)
        if result['frames'] != 1993 or result['prediction_objects'] != 3408 or result['GT_objects'] != 31419:
            raise ValueError('full fixture object coverage differs')
        original.write_json(OUTPUT / 'independent-readback.json', result)
        code = 0
    except BaseException as error:
        terminal.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    finally:
        terminal.update(at=now(), exit_code=code, last_phase=phase,
                        wall_seconds=time.monotonic() - wall, CPU_seconds=time.process_time() - cpu,
                        native_metric_executed=False, scientific_acceptance=False)
        original.write_json(OUTPUT / 'process-exit.json', terminal)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--grant', type=Path, required=True)
    parser.add_argument('--grant-sha256', required=True)
    args = parser.parse_args()
    sys.exit(run(args.grant, args.grant_sha256))
