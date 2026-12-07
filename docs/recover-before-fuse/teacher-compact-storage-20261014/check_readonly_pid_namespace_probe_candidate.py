"""Synthetic proc metadata controls; contains no actual experiment access."""
import json
from pathlib import Path
import tempfile
import unittest
from readonly_pid_namespace_probe_candidate import probe,task_matches,read_limited

TASK='1'*32
HOST='a'*12


class Controls(unittest.TestCase):
    def fixture(self,root,count=1):
        init=root/'1/root/etc';init.mkdir(parents=True);(init/'hostname').write_text(HOST+'\n')
        for i in range(count):
            path=root/str(60000+i);path.mkdir()
            (path/'environ').write_bytes(b'CLEARML_TASK_ID='+TASK.encode()+b'\0SECRET=never_export_this\0LOCAL_RANK=2\0CUDA_VISIBLE_DEVICES=2\0')
            fields=['S','1']+['0']*22;fields[11]='10';fields[12]='2';fields[17]='1';fields[19]='1234';fields[21]='7'
            (path/'stat').write_text(str(60000+i)+' (python3) '+' '.join(fields))
            (path/'comm').write_text('python3\n');(path/'wchan').write_text('futex_wait_queue')
            (path/'io').write_text('read_bytes: 100\nwrite_bytes: 0\nrchar: 200\nwchar: 0\n')
            thread=path/'task'/str(60000+i);thread.mkdir(parents=True);(thread/'wchan').write_text('futex_wait_queue')

    def run_fixture(self,count=1):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            root=Path(tmp);self.fixture(root,count)
            return probe({'target_task_id':TASK,'target_container_hostname':HOST},proc_root=root,sleep=lambda _:None)

    def test_exact_identity_and_no_secret_or_arguments_export(self):
        result=self.run_fixture();encoded=json.dumps(result)
        self.assertNotIn('never_export_this',encoded);self.assertNotIn('SECRET',encoded)
        self.assertFalse(result['original_task_signalled']);self.assertFalse(result['ptrace_used'])
        row=result['samples'][0]['processes'][0]
        self.assertEqual(row['PID'],60000);self.assertEqual(row['utime_ticks'],10)
        self.assertEqual(row['rank_selector_labels']['LOCAL_RANK'],'2')

    def test_wrong_hostname_refused_before_environment_scan(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            root=Path(tmp);self.fixture(root)
            with self.assertRaisesRegex(ValueError,'hostname differs'):
                probe({'target_task_id':TASK,'target_container_hostname':'b'*12},proc_root=root,sleep=lambda _:None)

    def test_wrong_task_and_missing_identity_fail_closed(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            root=Path(tmp);self.fixture(root)
            with self.assertRaisesRegex(ValueError,'no readable process'):
                probe({'target_task_id':'2'*32,'target_container_hostname':HOST},proc_root=root,sleep=lambda _:None)
        self.assertFalse(task_matches(b'OTHER=x\0',TASK))

    def test_process_cap_and_truncation_explicit(self):
        result=self.run_fixture(40)
        for sample in result['samples']:
            self.assertEqual(len(sample['processes']),32);self.assertTrue(sample['process_sample_truncated'])
            self.assertEqual(sample['matching_process_count'],40)
        self.assertLessEqual(len(json.dumps(result).encode()),64*1024)

    def test_proc_read_cap(self):
        with tempfile.TemporaryDirectory(dir='/output' if Path('/output').is_dir() else None) as tmp:
            path=Path(tmp)/'large';path.write_bytes(b'x'*100)
            with self.assertRaises(ValueError):read_limited(path,99)


def run_controls():
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    assert result.wasSuccessful()
    return {'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors)}


if __name__=='__main__':run_controls()
