"""Synthetic launch/ownership controls; never launch a process or use a GPU."""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import run_warmup_supervisor as subject


def contract():
    return {'CPU_threads': 2, 'original_native_num_epochs': 0,
            'CPU_memory_cap_bytes': 6442450944, 'GPU_memory_cap_bytes': 6442450944,
            'GPU_free_reserve_bytes': 2147483648, 'host_RAM_reserve_bytes': 6442450944,
            'host_disk_reserve_bytes': 8589934592, 'owned_total_output_cap_bytes': 2147483648,
            'maximum_native_execution_seconds': 21600, 'entry_source_sha256': subject.ENTRY_SHA}


class Controls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temporary.name).resolve()
        self.original_data = subject.DATA
        subject.DATA = self.root
        self.unit = 'rbf-dmstrack-warmup-fixture.service'
        self.group = '/user.slice/user-1000.slice/user@1000.service/app.slice/' + self.unit
        self.description = 'owned-fixture'
        self.invocation = 'a' * 32
        self.properties = {'Id': self.unit, 'ControlGroup': self.group,
                           'Description': self.description, 'InvocationID': self.invocation}

    def tearDown(self):
        subject.DATA = self.original_data
        self.temporary.cleanup()

    def identity(self, properties, invocation=None):
        return subject.unit_identity(properties, self.unit, self.group, self.description, invocation)

    def inventory(self, rows=None):
        p = self.root / 'fixture';p.write_bytes(b'original bytes')
        rows = rows if rows is not None else [{'path': str(p), 'bytes': p.stat().st_size,
                                               'sha256': subject.sha(p)}]
        manifest = self.root / 'inventory.json';manifest.write_text(json.dumps(rows))
        return {'path': str(manifest), 'sha256': subject.sha(manifest)}

    def command(self, extra_env=False, compatibility='glibc.rtld.execstack=2'):
        base = self.root / 'runtime';base.mkdir(exist_ok=True)
        env = {'PYTHONHOME': str(base), 'PYTHONPATH': str(base), 'LD_LIBRARY_PATH': str(base)}
        if compatibility is not None:
            env['GLIBC_TUNABLES'] = compatibility
        if extra_env:
            env['LD_PRELOAD'] = str(base)
        spec = {'runtime_environment': env, 'author_working_directory': str(base),
                'python': str(base / 'python'), 'warmup_entry': str(base / 'entry.py')}
        return subject.execution_command(spec, self.root / 'child.json', self.root / 'work',
                                         self.unit, self.description)

    def test_original_contract(self):
        subject.exact_contract(contract())

    def test_changed_original_budget_rejected(self):
        for field in ('CPU_threads', 'GPU_memory_cap_bytes', 'maximum_native_execution_seconds'):
            row = contract();row[field] += 1
            with self.assertRaisesRegex(ValueError, 'contract differs'):
                subject.exact_contract(row)

    def test_numeric_coercion_not_allowed(self):
        row = contract();row['CPU_threads'] = 2.0
        with self.assertRaisesRegex(ValueError, 'contract differs'):
            subject.exact_contract(row)

    def test_full_three_part_service_identity(self):
        self.assertEqual(self.identity(self.properties), self.invocation)

    def test_changed_invocation_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invocation changed'):
            self.identity(self.properties, 'b' * 32)

    def test_changed_description_rejected(self):
        self.properties['Description'] = 'other'
        with self.assertRaisesRegex(ValueError, 'identity not proved'):
            self.identity(self.properties)

    def test_other_cgroup_rejected(self):
        self.properties['ControlGroup'] = '/unrelated'
        with self.assertRaisesRegex(ValueError, 'identity not proved'):
            self.identity(self.properties)

    def test_other_unit_rejected(self):
        self.properties['Id'] = 'teacher2027.service'
        with self.assertRaisesRegex(ValueError, 'identity not proved'):
            self.identity(self.properties)

    def test_missing_invocation_rejected(self):
        self.properties['InvocationID'] = ''
        with self.assertRaisesRegex(ValueError, 'identity unavailable'):
            self.identity(self.properties)

    def test_new_command_preserves_isolation_and_no_restart(self):
        cmd = self.command()
        self.assertEqual(cmd[:2], ['systemd-run', '--user'])
        self.assertIn('--unshare-net', cmd)
        self.assertIn('--property=Restart=no', cmd)
        self.assertIn('--property=MemoryMax=6442450944', cmd)
        self.assertIn('--property=MemorySwapMax=0', cmd)
        self.assertIn('--property=CPUQuota=200%', cmd)
        self.assertIn('--property=RuntimeMaxSec=21600', cmd)
        at = cmd.index('--ro-bind');self.assertEqual(cmd[at:at + 3], ['--ro-bind', '/', '/'])

    def test_extra_runtime_environment_rejected(self):
        with self.assertRaisesRegex(ValueError, 'four-field'):
            self.command(extra_env=True)

    def test_missing_compatibility_setting_rejected(self):
        with self.assertRaisesRegex(ValueError, 'four-field'):
            self.command(compatibility=None)

    def test_extra_or_changed_tunable_rejected(self):
        for value in ('glibc.rtld.execstack=1', 'glibc.rtld.execstack=2:other=1', ''):
            with self.assertRaisesRegex(ValueError, 'specifically admitted'):
                self.command(compatibility=value)

    def test_compatibility_applies_only_after_isolation_to_new_python(self):
        cmd = self.command()
        flag = 'GLIBC_TUNABLES=glibc.rtld.execstack=2'
        self.assertEqual(cmd.count(flag), 1)
        self.assertGreater(cmd.index(flag), cmd.index('/usr/bin/env'))
        self.assertNotIn('--setenv=' + flag, cmd)

    def test_original_threads_and_bounded_tmpfs(self):
        cmd = self.command()
        for field in ('OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2',
                      'MPLCONFIGDIR=/tmp/matplotlib', 'TMPDIR=/tmp'):
            self.assertIn(field, cmd)
        at = cmd.index('--size')
        self.assertEqual(cmd[at:at + 4], ['--size', '134217728', '--tmpfs', '/tmp'])

    def test_original_import_path_order_preserved(self):
        binding = {'author_source': '/fixture/author', 'runtime_site': '/fixture/cuda',
                   'original_CPU_site_packages': '/fixture/cpu'}
        self.assertEqual(subject.native_pythonpath(binding, '/fixture/source').split(':'),
                         ['/fixture/source', '/fixture/cuda', '/fixture/cpu', '/fixture/author',
                          '/fixture/author/DMSTrack', '/fixture/author/AB3DMOT',
                          '/fixture/author/AB3DMOT/Xinshuo_PyToolbox', '/fixture/author/V2V4Real'])

    def test_input_full_SHA_then_tamper_rejected(self):
        record = self.inventory();self.assertEqual(subject.verify_inventory(record), 1)
        (self.root / 'fixture').write_bytes(b'changed bytes!')
        with self.assertRaisesRegex(ValueError, 'input bytes changed'):
            subject.verify_inventory(record)

    def test_duplicate_inventory_rejected(self):
        record = self.inventory();p = pathlib.Path(record['path']);rows = json.loads(p.read_text())
        p.write_text(json.dumps(rows + rows));record['sha256'] = subject.sha(p)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            subject.verify_inventory(record)

    def test_empty_inventory_rejected(self):
        with self.assertRaisesRegex(ValueError, 'empty'):
            subject.verify_inventory(self.inventory([]))

    def test_changed_admission_report_SHA_rejected(self):
        p = self.root / 'report.json';p.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'report SHA'):
            subject.bound_report({'path': str(p), 'sha256': '0' * 64})

    def test_changed_manifest_SHA_rejected(self):
        record = self.inventory();record['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            subject.verify_inventory(record)

    def test_unrelated_absolute_path_rejected(self):
        with self.assertRaises(ValueError):
            subject.data_path('/etc/passwd')

    def test_symlink_target_tamper_rejected(self):
        p = self.root / 'link';p.symlink_to('original')
        row = {'type': 'symlink', 'path': str(p), 'target': 'changed',
               'sha256': hashlib.sha256(b'changed').hexdigest()}
        with self.assertRaisesRegex(ValueError, 'symlink changed'):
            subject.verify_inventory(self.inventory([row]))

    def test_known_absent_unit_allowed_without_dispatch(self):
        fake = subprocess.CompletedProcess([], 1, 'LoadState=not-found\nInvocationID=\nControlGroup=\n', '')
        with mock.patch.object(subject.subprocess, 'run', return_value=fake):
            self.assertEqual(subject.show_unit(self.unit, allow_missing=True)['LoadState'], 'not-found')

    def test_unknown_unit_lookup_failure_not_absence(self):
        fake = subprocess.CompletedProcess([], 1, '', 'permission denied')
        with mock.patch.object(subject.subprocess, 'run', return_value=fake):
            with self.assertRaisesRegex(ValueError, 'cannot read'):
                subject.show_unit(self.unit, allow_missing=True)


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('execute synthetic controls on 216 only')
    unittest.main(verbosity=2)
