"""Offline frozen-contract and approval-gate controls; never invokes SDK or SSH."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch_real_virtual_storage_guarded_unbuffered_candidate_ssh112 as candidate


class Controls(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(candidate.CONTRACT.read_bytes())

    def test_current_candidate_pins(self):
        candidate.verify_contract(self.contract)

    def test_caps_cannot_change(self):
        for field in ('wall_seconds','RAM_bytes','swap_bytes','max_compact_bytes',
                      'max_output_representations_bytes','min_disk_free_reserve_bytes'):
            value = copy.deepcopy(self.contract)
            value['resource_contract'][field] += 1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                candidate.verify_contract(value)

    def test_archive_and_member_cannot_change(self):
        for field in ('archive_sha256','archive_bytes','member_name','binding_file_sha256'):
            value = copy.deepcopy(self.contract)
            value[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(AssertionError):
                candidate.verify_contract(value)

    def test_existing_numeric_reserve_cannot_disappear(self):
        value = copy.deepcopy(self.contract)
        value['existing_numeric_scratch_reservation_bytes'] = 0
        with self.assertRaises(AssertionError):
            candidate.verify_contract(value)

    def test_generated_program_tamper_rejected(self):
        for field in ('job','supervisor','deploy'):
            value = copy.deepcopy(self.contract)
            value['program_sha256'][field] = '0'*64
            with self.subTest(field=field), self.assertRaises(AssertionError):
                candidate.verify_contract(value)

    def test_source_tamper_rejected(self):
        value = copy.deepcopy(self.contract)
        key = next(iter(value['candidate_sources']))
        value['candidate_sources'][key]['sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            candidate.verify_contract(value)

    def test_missing_evidence_rejected(self):
        for field in ('candidate_sources','program_sha256','software_readbacks'):
            value = copy.deepcopy(self.contract)
            value[field] = [] if field=='software_readbacks' else {}
            with self.subTest(field=field), self.assertRaises(AssertionError):
                candidate.verify_contract(value)

    def test_predecessor_evidence_tamper_rejected(self):
        value = copy.deepcopy(self.contract)
        value['prior_real_attempt']['budget_enforcement_sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            candidate.verify_contract(value)

    def test_generated_linux_proof_tamper_rejected(self):
        value = copy.deepcopy(self.contract)
        value['generated_supervisor_Linux_readback']['sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            candidate.verify_contract(value)

    def test_missing_approval_precedes_network_and_sdk(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(candidate, 'AUTHORIZATION', Path(folder)/'absent.json'):
                with patch.object(candidate.subprocess,'run',side_effect=AssertionError('network must not run')):
                    with self.assertRaises(PermissionError):
                        candidate.main()

    def test_frozen_job_only_changes_qualified_reader_import(self):
        job, _, _ = candidate.programs()
        insertion = "sys.path.insert(0,str(root/'docs/recover-before-fuse/teacher-compact-storage-20261014'))\n"
        restored = job.replace(insertion, '').replace(
            'from run_virtual_teacher_storage_unbuffered_candidate import qualify',
            'from run_virtual_teacher_storage_qualification import qualify')
        self.assertEqual(ast.dump(ast.parse(restored)), ast.dump(ast.parse(candidate.original.JOB)))

    def test_exact_docker_command_preserved_except_client_timeout(self):
        old, _ = candidate.original.programs()
        _, new, _ = candidate.programs()
        def command(source):
            node = next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                        and any(isinstance(t,ast.Name) and t.id=='cmd' for t in n.targets))
            return node.value
        original = command(old)
        start = next(i for i,e in enumerate(original.elts) if isinstance(e,ast.Constant) and e.value=='docker')
        original.elts = original.elts[start:]
        self.assertEqual(ast.dump(original),ast.dump(command(new)))
        self.assertNotIn("'timeout'", new)
        self.assertIn('supervise(', new)


if __name__ == '__main__':
    unittest.main()
